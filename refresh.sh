#!/usr/bin/env bash
# Pull fresh data and rebuild site/data.json. Update manual_inputs.py (cap space, traded picks) first.
set -e; cd "$(dirname "$0")"; mkdir -p data out; cd data
B=https://github.com/nflverse/nflverse-data/releases/download; N=https://raw.githubusercontent.com/nflverse/nfldata/master/data
get(){ curl -fsSL -o "$2" "$1"; }
get $N/games.csv games.csv; get $N/draft_values.csv draft_values.csv; get $B/draft_picks/draft_picks.csv draft_picks.csv
get $B/contracts/historical_contracts.parquet contracts.parquet; get $B/stats_player/stats_player_reg_2026.csv player26.csv
get $B/snap_counts/snap_counts_2026.csv snaps26.csv; get $B/rosters/roster_2026.csv roster26.csv; get $B/players/players.csv players.csv; get $B/teams/teams_colors_logos.csv tc.csv
for y in $(seq 2018 2025); do [ -f snaps$y.csv ] || get $B/snap_counts/snap_counts_$y.csv snaps$y.csv; done
for s in def pass rush; do get $B/pfr_advstats/advstats_season_$s.csv adv_$s.csv; done
for y in $(seq ${HISTORY_FROM:-2022} 2026); do for x in "stats_player/stats_player_reg_$y p$y" "injuries/injuries_$y inj$y" "weekly_rosters/roster_weekly_$y rw$y"; do set -- $x; { [ $y -lt 2026 ] && [ -f $2.csv ]; } || get $B/$1.csv $2.csv; done; done
cd ..; python3 build.py; cp out/data.json site/data.json; echo "Done. Preview: python3 -m http.server -d site"
