# HiddenQuakes

A live map of small earthquakes under the island of Hawaii that are not on the public USGS list.

**[Open the live map](https://vishadshahcodes.github.io/hiddenquakes/)**

[![The map, with one quake selected and its ground recordings on the right](docs/map.jpg)](https://vishadshahcodes.github.io/hiddenquakes/)

Every hour it downloads recordings from 32 ground sensors. A neural network marks when shaking
reaches each sensor, and my detector works out which marks belong to the same quake, where it
happened, how deep, and how big. Click any quake to see the recordings behind it.

## Does it work?

I tested it on 24 random hours between 26 November and 24 December 2026 that I had not looked at
before. All settings were frozen first.

| Question | Result |
| --- | --- |
| How many quakes on the USGS list did it find? | 12 of 12 |
| How many more did it find in the same hours? | 64 |
| How many detections are probably coincidences? | 3.6% (95% range 2.2 to 4.7%) |
| How far are its locations from the USGS ones? | 2.8 km (median) |
| How far are its magnitudes from the USGS ones? | 0.28 (average) |
| Did sensors it never uses feel the new quakes too? | At least two did for 33 of the 51 I could check |

**One change came after this test.** The live map showed that a strong quake far out at sea could be
split into several wrong ones on the island. I added a check for that, which removed two of the 66
extra quakes I first counted. It removed two more in the 24 development hours and nothing else.

**Coincidences** are measured by shifting each sensor's arrivals to random times and running the
detector again. Real quakes fall apart when you do that, so whatever is still "found" is chance.

**The unused sensors** are 38 stations the detector never reads. For each new quake I predict when
its waves should reach the nearby ones, then look. They picked up an arrival at the predicted moment
34% of the time. At a moment just before the quake, that number is 0.3%. Most of these quakes are
around magnitude 1, so many are too weak for every nearby sensor to pick up.

## How it works

1. **Pick.** [PhaseNet](https://doi.org/10.1093/gji/ggy423), a neural network, marks P and S wave
   arrivals. I use weights trained on volcanic earthquakes, from
   [SeisBench](https://github.com/seisbench/seisbench).
2. **Group.** Each arrival votes for every place and time that could have caused it, over a 3D grid
   of the island. Peaks in the votes are candidate quakes. After each one is located, its arrivals
   are taken out and the search repeats.
3. **Locate.** A least-squares fit finds the position, depth and time that best explain the arrivals,
   using wave speeds for Hawaii's rock and a learned correction for each station.
4. **Clean up.** Strong quakes leave echoes that can look like extra quakes, so small detections that
   sit inside a bigger quake's shaking are removed. So are groups of arrivals that a single quake
   outside the map explains much better.
5. **Score.** A small model trained on real and scrambled data decides which candidates to keep.

Picking uses an existing network. Everything after it is written from scratch in this repository.

## Run it

```bash
pip install -e .[dev]
python -m hiddenquakes.live --backfill 24 --workers 4   # fill in the last day, a few minutes
python -m http.server --directory web                   # open http://localhost:8000
pytest                                                  # needs no downloads
```

To repeat the test (about 2 GB of recordings, stored in `~/.cache/hiddenquakes`):

```bash
python -m hiddenquakes.prepare      # download and pick arrivals
python -m hiddenquakes.calibrate    # station corrections, magnitudes, cutoff
python -m hiddenquakes.evaluate     # the 24 test hours
python -m hiddenquakes.crosscheck   # the unused sensors
```

`live.yml` updates the map on GitHub Actions and publishes it to GitHub Pages. `hourly.yml` starts it
every hour, because GitHub can drop scheduled runs. After a delay or a failed hour, the next run goes
back and checks what was not covered.

## Limits

- This is not a warning system, and it does not predict earthquakes. It finds ones that already
  happened, up to an hour or so later.
- It only maps quakes on or close to the island. Ones farther out at sea are left out.
- "Not on the USGS list" does not mean unknown to scientists. Observatories see many small events
  that they do not publish.
- Twelve listed quakes is a small sample. 12 of 12 is consistent with a true rate as low as 74%.
- The scrambling test measures chance groupings only. A blast or rockfall is a real signal, and the
  detector could report it as a quake.
- The wave-speed model is a simple layered one, so depths are the least certain number.
- My first 24 test hours showed the echo problem described above. I fixed it, kept those hours for
  development (`results/development_*.json`), and drew 24 new ones for the table.

## Credits

Recordings: USGS Hawaiian Volcano Observatory (HV), Pacific Tsunami Warning Center (PT) and the Global
Seismograph Network (IU), through [EarthScope](https://www.earthscope.org/). Official list:
[USGS](https://earthquake.usgs.gov/). Relief map: Terrain Tiles on AWS.
