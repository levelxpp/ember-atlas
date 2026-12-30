# Ember Atlas

Which of the world's coal mines stay hot, which are heating up, and can a model tell in advance?

Ember Atlas joins 6,511 surface coal mine outlines in 38 countries to 12 years of VIIRS satellite heat detections, removes heat that a nearby power, steel or cement plant explains, and tests a forecast on countries the model has never seen. It then goes down to 30 metres with Landsat: a second check on every hot mine, 14 winters of burning ground in Jharia, and a forecast of where Jharia will burn next.

**[Open the live dashboard](https://levelxpp.github.io/ember-atlas/)**. It looks for new Landsat images of Jharia every month and updates itself. The numbers on this page are from 30 December 2026.

![Overview](outputs/ember_atlas_overview.png)

![Jharia](outputs/jharia_burning.png)

## Findings

| Question | Answer |
| --- | --- |
| Where is the heat? | The Jharia coalfield in India gives 22.5% of all coal mine heat detections in 2023, the most of 1,775 sites. |
| Is Jharia cooling? | No. Landsat shows burning ground up 57%, from 36 to 56 hectares between the winters of 2013–16 and 2023–26 (Kendall p = 0.003). VIIRS heat was 18% higher in 2021–23 than in 2012–14, but that 12-year trend is not statistically clear (p = 0.12). |
| Who is cooling? | Chinese mines, down 59% (p < 0.001), and South African mines, down 47% (p = 0.009). |
| Which sites are changing? | Of 165 sites hot in six or more years, 22 are clearly rising and 37 clearly falling (false discovery rate under 10%). Nine of the rising ones are in India. |
| Is it just factories? | Mostly not. Only 37 of 709 heat sources at mines lie within 1 km of a known plant. They are left out. |

## Does it work?

**Forecast.** Trained on forecast years 2014–17 with the test country left out, then scored on 2021–23.

| Method | Average precision (95% interval) |
| --- | --- |
| XGBoost, unseen countries | **0.923** (0.896–0.950) |
| Rank by all heat so far | 0.889 (0.846–0.926) |
| Rank by hottest of last 3 years | 0.878 (0.836–0.917) |
| Rank by heat this year | 0.815 (0.763–0.865) |

The gain over the best rule is 0.034, with a 95% interval of 0.007 to 0.064.

**A second satellite.** Landsat is not used to build the atlas, so it can check it. Each site hot in 2021–23 was paired with a cool mine of similar size. In at least half of its clear images, Landsat found burning ground at 77% of the hot sites and 34% of the cool ones (182 pairs, McNemar p < 0.001).

**Where Jharia burns next.** Of ground that did not burn this winter, which will burn next winter? The models learned from winters up to 2021–22, were stopped using 2022–23, and were scored on the four winters from 2023–24.

| Method | New burning ground caught by watching 2% of the area |
| --- | --- |
| XGBoost and U-Net together | **64%** |
| XGBoost | 62% |
| U-Net | 58% |
| Rule: nearest to burning ground | 56% |
| Rule: hottest surface | 31% |

The gain over the best rule is 8 percentage points (95% interval 3 to 13, resampling 1.5 km blocks). The U-Net's score moves by a point or two from one computer to another.

**Real coal fires.** Of nine fires documented elsewhere, six show up. Random coal mines in the same countries would give 3.4 (p = 0.02). The three misses are Centralia (USA), Burning Mountain (Australia) and the Szarlota dump (Poland). Sources are in [`reference/documented_fires.csv`](reference/documented_fires.csv).

## An open test

On 30 December 2026 the project saved its warning zone for the winter of 2027–28 in [`forecasts/`](forecasts), next to the zone that the simple distance rule would pick. The saved file does not change. When that winter ends, the monthly update scores both and shows the result on the dashboard, good or bad.

## What did not work

- **Predicting new heat.** Of 1,527 sites cool up to 2020, only 6 turned hot in 2021–23. That is too few to train or judge a model. The forecast mostly says which hot mines stay hot.
- **Deep fires.** Landsat's 30 m pixels do not rescue the three misses above. It sees almost nothing at them, because it needs ground that glows at the surface.
- **The U-Net alone.** It did not beat XGBoost. It only helps a little when the two are averaged.

## Limits

- More burning ground in Jharia does not prove more fire underground. Open-cast mining digs down to buried fires and exposes them.
- The Landsat test also finds "burning" ground at a third of the cool mines. Very bright roofs can trigger it.
- The winter of 2026–27 has only November and December images so far.
- Heat is not proof of a fire. Coke ovens and small works missing from the plant list can remain.
- The fire check is small, and some search areas are wide. In China an 8 km circle around a random coal mine finds heat three times in four.
- The heat dataset keeps only sources that persisted, so short fires are absent.
- Mine outlines are recent. Some mines may not have existed in 2012.
- Columns before 2012 are labelled VIIRS in the source, but the satellite had not been launched, so they are not used.
- This is research, not a safety warning.

## Run it

```bash
pip install -r requirements.txt
make data      # about 40 MB of open data
make atlas     # build, model, validate, Landsat, export, figures (about 30 minutes, 1.5 GB of images)
make test
make serve     # dashboard and API on http://localhost:8000

docker build -t ember-atlas . && docker run -p 8000:8000 ember-atlas
```

Questions in plain English need `ANTHROPIC_API_KEY` on the server, so the live page leaves that box out.

## How it is built

```
src/build.py      spatial join: mines, heat, plants, countries (GeoPandas)
src/model.py      leave-country-out forecast with spatial bootstrap (XGBoost)
src/validate.py   documented fires, trends with false discovery control
src/landsat.py    finds burning ground in Landsat 8 and 9 images (rasterio, STAC)
src/jharia.py     burning ground by winter and the next-winter forecast (XGBoost, PyTorch U-Net)
src/worldcheck.py the second-satellite check at 364 mines and nine documented fires
src/assistant.py  plain English to checked, read-only SQL (Claude, DuckDB)
src/api.py        JSON API and dashboard (FastAPI)
sql/queries.sql   CTEs and window functions; run with python src/run_sql.py
docs/             interactive map (D3)
evals/            reference questions and SQL for the assistant
forecasts/        saved warning zones, with the date they were made
.github/          tests, Docker check, monthly update, publishing (GitHub Actions)
tests/            25 tests
```

The assistant's retry loop and SQL guard are tested with a stand-in model. It has not been scored against a live model yet. GitHub Actions builds the Docker image on every push, starts it and checks its answers.

## Data

- Yadav, P. (2026). Global Surface Coal Mine Polygons. [doi:10.5281/zenodo.20759680](https://doi.org/10.5281/zenodo.20759680), CC BY 4.0
- Ma, C. and Wang, J. (2026). Extended annual GIHS dataset from 2000 to 2023. [Zenodo 20960492](https://zenodo.org/records/20960492), CC BY 4.0
- Guevara, M. et al. (2026). Improved global point source emissions dataset. [Zenodo 24501216](https://zenodo.org/records/24501216), CC BY 4.0
- Landsat 8 and 9 Collection 2 Level 2, U.S. Geological Survey, read from [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/dataset/landsat-c2-l2)
- Borders and towns: Natural Earth, public domain. D3: ISC licence.

## Related work

[Jharia Fire Watch](https://github.com/ADCobra/Jharia-Coal-fields) follows fires inside Jharia from Landsat passes. Ember Atlas starts from all countries, checks one satellite against another, and tests its Jharia forecast on winters it has not seen.
