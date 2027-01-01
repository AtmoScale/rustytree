# Decode plans

A radar store holds hundreds of groups with a handful of layouts, and
xarray's CF decoding of a group depends on its layout and the decoding
options alone (the variable names, and each variable's dtype, dimension
names and attributes), except where xarray infers a CF time
dtype from the stored values. The walk gives every variable a signature
string holding those and its codec setup (`var_signature` in `src/walk.rs`, built off the GIL;
the shape and chunk shape are left out, except that a sharded array on a
`regular` grid keeps its shard shape). An `open_datatree` or `open_groups`
of more than one group makes one `OpenPlans` (`python/rustytree/_decode_plan.py`) and drops
it with the open:

- `_RustyDataStore.get_variables` makes each variable's setup (its dtypes,
  decoded `_FillValue` and codec keys of `encoding`) once per signature, and
  records the group's layout key: its variable names, each with the id of what
  its decode depends on (`OpenPlans.decode_id`: dtype, dimension names,
  attributes, and the names of the codec keys of `encoding`), and whether each
  one's values are in memory. Groups that differ only in codecs, shard shape or
  fill value have one layout: a replay takes those from the group's own
  `encoding`.
- `_node_to_dataset` resolves the group's decoding options as without plans
  (`_time_decoding`: default time decoding becomes
  `CFDatetimeCoder(infer_dtype="metadata")`, see *CF time decoding* in
  `docs/usage/times.md`) and asks `_decode_plan.replay` for the group, keyed by
  its layout and its `coordinates` attribute. For a group of a planned layout
  it gets the group rebuilt from the plan around its own arrays, attributes
  and encoding. Otherwise it decodes the group itself through
  `decode_cf_variables`, exactly once, and for the first group of a layout
  hands the result to `_decode_plan.record`, together with
  copies of the inputs `replay` took before the decode. `record` notes how
  each decoded variable was made from its input: the
  `_ElementwiseFunctionArray` functions xarray put over the input array, and
  where each attribute and encoding entry came from (the input's own attrs
  or encoding, or a constant).

The decoding options are not part of the key. Every group of one open is
decoded with the same options, as `_time_decoding` resolves them for the
group's variable names: a per-variable mapping resolves by name, and the
names are part of the layout, so two groups of one layout in one open are
always given equal options for each of their variables; and plans are never
shared between opens. The options only decide whether an open uses plans at
all (`_plannable_options`): it does when every option is of a type the
plans recognise, that is a plain value (str, bool, None), exactly a
`CFDatetimeCoder` or `CFTimedeltaCoder` whose settings are plain values, a
per-variable mapping (exactly a `dict`, or the false `_FalsyDict` an empty
`decode_times` mapping resolves to) with str names and recognised values, or
a list of plain values (`drop_variables`). Every default open carries the
two coders, so plans are used on default opens. A coder subclass, which may
decode in its own way, or any value not listed, leaves every group of the
open to xarray.

CF times: with metadata inference xarray wraps a time variable in
`functools.partial(_decode_cf_datetime_as, dtype=...)`, which checks every
decoded chunk against the dtype metadata gave. A replay puts the same
function over the group's own array, so a replayed group whose values need
another dtype raises xarray's `ValueError` when they are decoded (at open
for a dimension coordinate on a default open, whose index decodes it, and at
the first read otherwise), as without plans. Where xarray infers the dtype
from the first and last values instead (a caller's
`CFDatetimeCoder(infer_dtype="data")`, and the metadata coder where metadata
cannot decide, such as `days since 0001-01-01` with a standard calendar),
the step is `xarray.coding.times.decode_cf_datetime`, and that
dtype belongs to the group's values: such a layout is not planned. A
timedelta's dtype comes from its `dtype` attribute or the coder's
`time_unit`, and its step (`decode_cf_timedelta`) is replayed. Any other
step that declares a `datetime64`, `timedelta64` or `object` dtype is not
recognised and its layout is not planned, so a change to xarray's time
decoding falls back to xarray rather than to a wrong dtype.

No group's inputs are decoded twice: xarray may change an input variable's
attributes in place while decoding it (it pops `_FillValue` and
`missing_value` when `concat_characters=False`, and adds a time variable's
`units` and `calendar` to its bounds variable), so a second decode of the
same inputs would give another result; the plan is made from the copies.
An error raised by xarray's decode reaches the caller as it is, as without
plans. Nothing in the plans touches process-wide state: no warning filter,
registry or display function is used or replaced, nothing in xarray is
replaced, and no lock is shared between opens.

Decode warnings: xarray issues them from its decode, at the first frame
outside xarray, which is the `decode_cf_variables` call in
`_node_to_dataset` (`rustytree/backend.py`), the same function as without
plans. A layout whose decode warns is planned like any other, since the
plan describes the decode's result, which is the same for every group of
the layout. Replayed groups do not go through xarray's decode, so a warning
xarray issues from its CF decode (for example "Ambiguous reference date
string" from metadata inference of `days since 1-1-1` with a non-standard
calendar, or a `SerializationWarning` about several fill values) is issued
for the first group of each planned layout in an open, not for every group:
fewer copies of the same warning than without plans. Warnings issued later,
when values are decoded (an index built, a variable read), are issued as
without plans. A layout whose time dtype is read from values is not
planned, so its warnings (such as "Unable to decode time axis") are all
issued as without plans. The `FutureWarning` for the deprecated
`use_cftime` keyword is issued by rustytree once per open before any
decode, with or without plans.

Warnings issued when a `Variable` or a group Dataset is constructed, such as
xarray's `UserWarning` "Duplicate dimension names" for a variable `v(x, x)`,
are issued for every group, replayed groups included, but from other lines
of code than on earlier releases (a replayed group's variable is built in
`_decode_plan`, and the Dataset in `_group_dataset`). So the number of
copies shown can differ from earlier releases: under an "always" filter,
because a replayed group skips the copies the decode itself makes (for that
warning on a local tree of three such groups: 24 copies on `main` and with
plans off, 22 with plans on), and under Python's default filters, which show
a warning once per location, because the locations differ. A group with a
variable that repeats a dimension name is built by the Dataset constructor,
as on earlier releases (the coordinates route copies each variable more
often, and xarray warns at every copy).

Anything a plan cannot reproduce exactly is decoded by xarray, as without
plans: another wrapper than `_ElementwiseFunctionArray` (a boolean or
endianness wrapper, character stacking), a new mutable attribute or encoding
value, an `object`-dtype input, a time step whose dtype was inferred from
values or that is not recognised (above), and any exception while making or
replaying a plan (a replay changes none of its inputs, so xarray then
decodes them as they came from the store); and every group of an open with a
decoding option `_plannable_options` does not recognise. An exception while
making or replaying a plan, or while building a group Dataset from its
coordinates, is logged at DEBUG level (loggers `rustytree._decode_plan` and
`rustytree.backend`) with its traceback and the group's path, so that a bug
in that code shows as more than a lost speed-up.

The plans rely on these xarray names that are not part of xarray's public
API:

- `xarray.coding.common._ElementwiseFunctionArray`: its constructor, and
  its `array`, `func` and `_dtype` attributes;
- `Variable._data`;
- the `fastpath=True` argument of the `Variable` constructor, used only in
  `_decode_plan` (a replayed variable). `backend.py` builds every input
  variable of every open (`open_dataset`, one-group and tree opens) with the
  public constructor, as `main` did; `_index.py` uses `fastpath=True` for
  its lazy index variables, as before;
- `xarray.coding.times._decode_cf_datetime_as`, read only, to recognise the
  metadata time step by identity;
- `xarray.coding.times.decode_cf_datetime` and `decode_cf_timedelta`, which
  are not underscore-prefixed, but not part of xarray's exported API either,
  read only, to recognise the other time steps by identity.

`_decode_plan` imports each under a guard. The first three are checked at
import (the wrapper keeps what the plans read, and a `Variable` built with
`fastpath=True` keeps the wrapper as `_data`); when one is missing or
behaves otherwise, `_decode_plan.ENABLED` is False and every group is
decoded by xarray. A missing time function only makes the time steps it
would recognise unplannable, so those layouts are decoded by xarray for
every group and the others are still replayed.

In every `open_datatree` of more than one group, with or without plans
(`ENABLED` False included), and in every `lazy_indexes=True` `open_datatree`, the
group Dataset is built as the `Coordinates` of all its variables with the
data variables demoted (`Coordinates.to_dataset().reset_coords(...)`),
which skips the constructor's merge; a group with a variable named like a
dimension it is not the 1-D coordinate of, or with a variable that repeats
a dimension name, is built by the constructor, which checks that.

What plans cost where they save nothing: on a local tree of 2,000 groups
that all have different layouts, so that every group is recorded and none
replayed, an open took about 3 to 6 percent longer and held about 10 MB
more transient memory than with plans off (measured in review, build not
recorded; the open does not stop recording after a number of layouts that
do not repeat).

While the groups are decoded and the tree is built, Python's garbage collector
is off (`_gc_pause.gc_paused`, #311): the build allocates only objects that stay
alive, and on a tree of hundreds of groups the collections took about a quarter
of the Python time. The walk before it runs with the collector on. Opens in
several threads share one pause, and a collector the caller had turned off stays
off.

How much a plan saves is in the Python decode step of each replayed group;
the pull request (#149) reports the measurements.
