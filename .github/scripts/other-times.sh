#!/usr/bin/env bash
# other-times.sh: run every test of the package in the current folder at the times that break code: before the hour
# when the Grid'5000 rules change, in a weekend night, at New Year, when the clocks go forward and back, on 29
# February. Each run has its own time zone and language. libfaketime moves the clock of the tests and of all they
# start, then lets it run. The dates of files stay real: libfaketime counts its shift twice when a test sets one.
# It needs Linux, libfaketime (Debian and Ubuntu: apt install libfaketime) and the languages below (locale-gen).
#   cd packages/corpus && make other-times
set -euo pipefail
faketime="$(find /usr/lib -name libfaketimeMT.so.1 -print -quit)"
[ -n "$faketime" ] || { echo "other-times.sh: libfaketime is not installed" >&2; exit 1; }

failed=0
while IFS='|' read -r moment zone language why; do
  # A language that is missing would be passed over without a word.
  grep -qix "${language/UTF-8/utf8}" <<< "$(locale -a)" || { echo "other-times.sh: no $language here" >&2; exit 1; }
  shift="$(($(date -d "$moment UTC" +%s) - $(date +%s)))"
  echo "::group::$why: $moment UTC, in $zone and $language"
  TZ="$zone" LC_ALL="$language" LD_PRELOAD="$faketime" FAKETIME="$(printf '%+d' "$shift")" NO_FAKE_STAT=1 \
    make --no-print-directory test-all < /dev/null || { echo "::error::The tests fail $why ($moment UTC)"; failed=1; }
  echo "::endgroup::"
done << 'MOMENTS'
2027-07-14 06:30:00|America/Los_Angeles|C.UTF-8|half an hour before 09:00 in Paris
2027-07-17 22:30:00|America/St_Johns|tr_TR.UTF-8|in a weekend night
2027-12-31 23:59:50|UTC|fr_FR.UTF-8|at New Year
2027-03-28 00:59:30|Europe/Paris|fr_FR.UTF-8|when the clocks go forward
2027-10-31 00:59:30|Europe/Paris|C.UTF-8|when the clocks go back
2028-02-29 12:00:00|Asia/Kolkata|C.UTF-8|on 29 February
MOMENTS
exit "$failed"
