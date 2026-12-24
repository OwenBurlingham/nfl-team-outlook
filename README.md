# NFL team outlook

A website that rates every NFL team on where it stands now and where it's headed, using betting lines, contracts, player production and draft history.

**Live site:** https://owenburlingham.github.io/nfl-team-outlook/

## What's on the site

- **Rankings:** how many points better or worse each team is than an average team, plus playoff and title odds and a matchup predictor.
- **Outlook:** a two-to-three-year score that blends current strength, contract value, cap space, draft capital, past results and drafting record. You can change the weights.
- **Money:** what each player is paid compared with what his production is worth, this season and going forward.
- **Draft:** how every pick since 2016 has done compared with what his draft slot usually produces.
- **Teams:** one page for each team.
- **Be the GM:** cut, trade, re-sign or add players and see what it does to a team.
- **How it works:** the full method, with its weak spots.

## How the ratings work

**Team strength** comes only from point spreads and moneylines, never final scores. Lines for this week's and next week's games count most. Lines from games already played count much less and fade quickly, but they're needed to compare teams whose upcoming games don't connect.

**Production worth** counts how many veterans at a player's position outplayed him, then prices him at the veteran contract in that spot. Rookies are priced the same way but don't push veterans down, because the draft sets their pay. A team's total for this season also subtracts dead money.

**Expected worth** projects next season from the last three years, playing time, age and a small injury adjustment. A cheap contract only counts for the seasons the team still controls the player.

**Draft grades** compare each player's career value with the usual result for his draft slot.

## How accurate it is

Average miss when predicting the final margin of 1,398 games from 2020 to 2026, two weeks ahead of time.

| Method | Average miss |
|---|---|
| Sportsbook closing line | 9.76 points |
| This model | 10.14 points |
| Ratings from scores alone | 10.42 points |

The sportsbooks are still better, so this is a ranking tool and not a betting edge.

## Known limits

- PFF grades are paid data and aren't included. Subscribers can add their own files on the Money page, and those files stay in the browser.
- Offensive linemen show a range, because public data can't separate a lineman from his line.
- Expected worth can't see how serious an injury is.
- The GM tab doesn't cover restructures, extensions or fifth-year option decisions.

## Updates

GitHub rebuilds the site every Tuesday morning. If an update fails or the data looks wrong, the last good version stays up.

Four things have no free feed and are updated by hand in `manual_inputs.py`: 2027 cap space, dead money, traded draft picks and retired players. Change `CAP_DATE` in the same file when you update them. Saving the file on GitHub rebuilds the site.

## Setup

1. Put these files in a public GitHub repository, including the `.github` folder.
2. In **Settings > Pages**, set Source to **GitHub Actions**.
3. In the **Actions** tab, open **Update site** and press **Run workflow**.

To run it on your own computer:

```bash
pip install -r requirements.txt
bash refresh.sh
python3 -m http.server -d site
```

Then open http://localhost:8000.

## Files

| File | What it does |
|---|---|
| `power.py` | Team ratings and their accuracy test |
| `project.py` | Expected worth projection |
| `build.py` | Season simulation, contract values, draft grades and the site's data |
| `tune.py` | Retunes the expected worth projection |
| `ol_test.py` | Measures how much teams pay linemen for being on a good line |
| `manual_inputs.py` | Cap space, dead money, traded picks and retired players |
| `refresh.sh` | Downloads the data and rebuilds everything |
| `check.py` | Stops a bad update from going live |
| `site/` | The website |
| `.github/workflows/update.yml` | The update schedule |

To retune `project.py`, run `HISTORY_FROM=2018 bash refresh.sh`, then `python3 tune.py`, and copy the winning settings into `P0`.

**New season:** the code is set to 2026. For 2027, change `SEASON` in `build.py`, along with the season years and file names in `build.py`, `project.py`, `refresh.sh` and `site/index.html`, then update `manual_inputs.py`.

## Data sources

- [nflverse](https://github.com/nflverse/nflverse-data) for lines, scores, stats, snaps, rosters, injuries, contracts and draft history. It draws on Pro Football Reference and Over the Cap.
- [Over the Cap](https://overthecap.com) for 2027 cap space and dead money.
- [Wikipedia](https://en.wikipedia.org/wiki/2027_NFL_draft) for traded 2027 picks.

Each source has its own terms. Check them before using this project commercially.

This is an independent project. It isn't affiliated with the NFL, its teams, PFF or any sportsbook.
