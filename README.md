# Road collision severity in Great Britain (2021-2023)

A small analysis project built around one question: **among police-reported injury collisions, what circumstances go with a fatal or serious outcome, and how much of that can a model recover on a year it has not seen?**

It uses SQL (SQLite), Python (pandas, scikit-learn), a leakage-aware evaluation and a Streamlit app. It is a standalone piece, different in kind from a typical web or scripting project: this one is evaluation and honest limits.

## Why this topic
The project was scoped in October 2026 against four UK data internship adverts reviewed at the time (United Utilities Data Analyst Intern, Arm Data Analytics Intern, Moloco Data Science Intern London, InPost UK Graduate Data, Analytics & AI Partner). They all asked for SQL or Python (most wanted both), most named a visualisation tool or dashboards, and the ones that mentioned modelling talked about *evaluating* it and explaining findings to non-specialists. So the project has a SQL layer with window functions, a train/test split by year, and a plain-English reading of what the numbers do and do not say.

## Data
DfT Road Safety Data (STATS19) collision, casualty and vehicle files for 2021, 2022 and 2023, downloaded on first run from data.dft.gov.uk. Published by the Department for Transport under the Open Government Licence v3.0. Page: https://www.data.gov.uk/dataset/cb7ae6f0-4be6-4935-9277-47e5ce24a11f/road-safety-data

- Covers **Great Britain**, not Northern Ireland.
- Only collisions reported to the police where someone was injured. Many minor ones are never reported.
- The CSVs are not in this repository. They are fetched on first run (about 160 MB across the collision, casualty and vehicle files) and cached in `data/`.
- Contains public sector information licensed under the Open Government Licence v3.0.
- The map step also downloads local-authority boundaries (Local Authority Districts, December 2023, UK BGC) and the 2022-to-2023 code lookup from the Office for National Statistics Open Geography Portal, also Open Government Licence v3.0.
- The per-mile step also downloads DfT road traffic estimates (regional traffic by vehicle type, summed to Great Britain), accredited official statistics, Open Government Licence v3.0. Page: https://roadtraffic.dft.gov.uk/downloads

## Run it on a Mac
Every run behind this README was done by the AI assistant, on Linux with Python 3.10: first in October 2026, then reproduced on 22 November 2026, 24 November 2026, 25 November 2026, 26 November to 9 December 2026, and 1 January 2027 (117 tests passing, the new change test run on a fresh download of the 2021-2023 DfT files). The full pipeline was last re-run end to end on 9 December 2026, metrics unchanged. It has not been run on a Mac, so if a step fails there, the error message is the lead to follow.

Open Terminal in this folder.

    python3 --version                  # 3.10 or newer recommended
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python -m pytest -q                # 117 tests, offline, a few seconds
    python run_analysis.py             # downloads data, prints metrics, writes charts to outputs/
    streamlit run app.py               # opens the app in your browser

The first `run_analysis.py` or app start needs internet.

## What is in the folder
| File | What it does |
|---|---|
| `roadrisk.py` | Download, cleaning, features, Wilson intervals, models, evaluation. Everything else imports this. |
| `sql/queries.sql`, `sqlstore.py` | Four analytical SQL queries (GROUP BY/HAVING, CTE, LAG, RANK, conditional AVG) run on an in-memory SQLite copy. |
| `run_analysis.py` | Command-line run, writes `outputs/metrics.json` and charts. |
| `app.py` | Streamlit app: explore, SQL results, model check, scenario tool. |
| `lamap.py` | Local-authority severity map: ONS boundaries, the 2022-to-2023 code lookup, and the choropleth. |
| `lamiles.py` | Per-mile map: KSI collisions per billion vehicle-miles by highway authority, joining DfT local-authority traffic estimates. |
| `whorisk.py` | Who-is-involved views: fatal share by casualty age band, fatal/serious share by vehicle type. Descriptive only. |
| `casualtymode.py` | Casualty-mode view: of all casualties in each road-user group, the share killed or seriously injured, and the fatal share among those. Descriptive only. |
| `policeforce.py` | Police-force view: each force's reported KSI share of collisions next to its injury-based recording share, alphabetical with a rank correlation. Descriptive only. |
| `monthly.py` | Calendar-month view: reported collisions per month next to the share fatal or serious, with a per-year seasonal check. Descriptive only. |
| `monthmix.py` | Monthly casualty-mix view: vulnerable-road-user share by month, within-group severity by month, and a shift-share decomposition. Descriptive only. |
| `nightroad.py` | Night-by-road-class view: KSI share in daylight, lit darkness and unlit darkness for each road class, with dark-minus-daylight gaps. Descriptive only. |
| `vehcount.py` | Vehicle-count view: KSI share for single-, two- and three-or-more-vehicle collisions, urban against rural. The descriptive read of a model feature. |
| `junction.py` | Junction-type view: KSI share by road layout, using the historical junction codes. Descriptive only. |
| `whhurt.py` | Who-gets-hurt view: the fatal/serious casualty mix by road-user type, London against the rest of GB. Descriptive only. |
| `yeartrend.py` | Three-year trend: severity share and per-mile KSI by year, with the COVID and recording caveats. Descriptive only. |
| `severitychange.py` | Whether the recorded severity share actually changed between years: Newcombe intervals on the difference, overall and urban/rural. Descriptive only. |
| `recording.py` | The recording change measured directly: injury-based adoption by year, KSI share by recording system. Descriptive only. |
| `urbanrural.py` | Urban vs rural severity per collision, overall and by speed-limit band. Descriptive only. |
| `lightcond.py` | Daylight vs darkness severity per collision, overall and urban/rural. Descriptive only. |
| `weather.py` | Weather and road-surface severity per collision. Descriptive only. |
| `roadclass.py` | Road-class (motorway, A, B, C, unclassified) severity per collision, overall and urban/rural. Descriptive only. |
| `weekday.py` | Day-of-week collision counts and severity share, with a year-by-year check. Descriptive only. |
| `adjusted.py` | DfT's severity-adjusted series compared with the raw serious share, per year and by recording system. Descriptive only. |
| `exposure.py` | Per-mile view: fatal/serious involvement per billion vehicle-miles, joining DfT traffic estimates. Descriptive only. |
| `tests/test_roadrisk.py` | Tests on synthetic data shaped like the DfT file. |
| `tests/test_lamap.py` | Tests for the map: code folding, dropped codes, thin-authority rule, intervals. |
| `tests/test_lamiles.py` | Tests for the per-mile map: district-to-county folding, the Cumbria quirk, rate intervals. |
| `tests/test_whorisk.py` | Tests for the who-is-involved views on synthetic casualty and vehicle frames. |
| `tests/test_casualtymode.py` | Tests for the casualty-mode view: KSI and fatal shares, min_n rule, order, year split, loader. |
| `tests/test_policeforce.py` | Tests for the police-force view: KSI and adoption shares, min_n rule, name fallback, rank correlation, casualty-to-force join. |
| `tests/test_monthly.py` | Tests for the month view: date parsing, unparsed dates dropped, min_n rule, per-year split, chart. |
| `tests/test_monthmix.py` | Tests for the month-mix view: VRU share, min_n rule, shift-share decomposition identity, casualty-to-month join, chart. |
| `tests/test_nightroad.py` | Tests for the night-by-road-class view: cell shares, unmapped class and light codes dropped, min_n rule, gap arithmetic, chart. |
| `tests/test_vehcount.py` | Tests for the vehicle-count view: grouping, zero and missing counts dropped, min_n rule, gap arithmetic, loader, chart. |
| `tests/test_junction.py` | Tests for the junction view: historic code mapping, unknown codes dropped, min_n rule, gap arithmetic, loader, chart. |
| `tests/test_whhurt.py` | Tests for the casualty-mix view: road-user grouping, London split, intervals. |
| `tests/test_yeartrend.py` | Tests for the trend view: yearly aggregation, traffic joining, intervals. |
| `tests/test_severitychange.py` | Tests for the change test: Wilson and Newcombe intervals, noise vs real change, group filter, the real 2021-2023 numbers. |
| `tests/test_recording.py` | Tests for the recording view: KSI flag logic, adoption shares, intervals. |
| `tests/test_urbanrural.py` | Tests for the urban/rural view: area shares, speed bands, min_n rule, intervals. |
| `tests/test_lightcond.py` | Tests for the light view: code grouping, dropped codes, min_n rule, intervals. |
| `tests/test_weather.py` | Tests for the weather view: code grouping, dropped codes, min_n rule, intervals. |
| `tests/test_roadclass.py` | Tests for the road-class view: code grouping, dropped codes, order, min_n rule, intervals. |
| `tests/test_weekday.py` | Tests for the weekday view: Monday-first order, the Sunday code, intervals, year split. |
| `tests/test_adjusted.py` | Tests for the adjusted view: fatal handling, year shares, rise in points, system split, loader filters. |
| `tests/test_exposure.py` | Tests for the per-mile view: traffic summing, group merging, rate intervals. |
| `outputs/` | Charts and metrics from the most recent run, so you can see results before running anything. |

## Did the severity share really change?

The trend view plots the yearly severity share with intervals. The question behind it is whether a year-on-year move is bigger than sampling noise. `severitychange.py` answers that directly: each year gets a 95% Wilson interval, and the difference between two years gets Newcombe's hybrid score interval, the recommended interval for a difference of independent proportions. A change is called distinguishable only when that interval excludes zero. No p-value is quoted; the interval is the useful statement.

```bash
python -c "import severitychange as s; s.main()"     # needs the DfT files in data/
```

Real result on the 2021-2023 collision files (`outputs/severity_change.png`):

| Group | Change | 95% interval | Distinguishable from no change? |
| --- | ---: | --- | --- |
| All reported collisions, 2021→2022 | +1.01 pp | +0.65 to +1.37 | yes |
| All reported collisions, 2022→2023 | +0.42 pp | +0.05 to +0.78 | yes |
| Urban, 2021→2022 | +1.05 pp | +0.63 to +1.47 | yes |
| Urban, 2022→2023 | +0.51 pp | +0.08 to +0.93 | yes |
| Rural, 2021→2022 | +0.85 pp | +0.16 to +1.53 | yes |
| Rural, 2022→2023 | +0.16 pp | -0.52 to +0.85 | **no** |

So the recorded fatal-or-serious share rose in both steps nationally, and the 2022→2023 rise is carried by urban collisions: the rural change that year is small enough to be noise. That is a statement about what police recorded, not about roads getting more dangerous: injury-based recording classifies more casualties as serious, and 2021 traffic was still COVID-depressed. Slicing many groups also invites false positives, so one flagged group is a prompt to look, not a finding.

The tests cover the interval maths (including the edges at 0 and 1), an identical pair of years, a clear change, a small shift correctly called noise, reading counts from a file with a group filter, and the real numbers above when the DfT files are present.

## Design decisions (good interview material)
- **Target.** Fatal or serious = 1, slight = 0 (about 23% of collisions).
- **Leakage.** The feature list leaves out `number_of_casualties`, police attendance and the DfT adjusted-severity columns. They are recorded after, or computed from, the outcome. A test checks they are not in the feature list, and another checks the model scores near 0.5 AUC on pure noise.
- **Split by time.** Train on 2021-2022, test on 2023. A random split would let the model see the same period it is tested on.
- **Baselines.** "Always predict the average", then logistic regression, then gradient boosting. The simpler model is the thing to beat.
- **Metrics.** ROC AUC, PR AUC (the classes are imbalanced), Brier score for probability quality, top-decile lift, and a calibration chart.
- **Intervals.** Wilson 95% intervals on every rate, and a minimum group size, so small groups do not look dramatic.

## Results
From the assistant's run of 22 November 2026, on a fresh download of the DfT files. Test year 2023, 104,258 collisions, 23.9% fatal or serious.

| Model | ROC AUC | PR AUC | Brier | Top-decile lift |
|---|---|---|---|---|
| Predict the average | 0.500 | 0.239 | 0.182 | n/a |
| Logistic regression | 0.615 | 0.321 | 0.177 | 1.58 |
| Gradient boosting | 0.641 | 0.344 | 0.174 | 1.71 |

That is a modest gain, and the useful finding is how modest. The recorded circumstances carry some signal about severity, but most of what decides severity (impact speed, vehicle types, who was involved, their age) is not in these columns.

Some SQL results: 60 mph rural roads have the highest fatal/serious share (34.2%), 20 mph urban the lowest (17.7%). The share in darkness was higher than in daylight at all six speed limits that met the sample cutoff. Hours 0-5 have the highest share (about 29-31%) with far fewer collisions.

The SQL daylight comparison shows both sample sizes and counts unknown light conditions separately. Darkness with unknown street lighting still counts as darkness because the time-of-light category is known. A speed limit is included only if both groups have at least 200 reported collisions. At 30 mph, 25.0% of 46,390 collisions in darkness were fatal or serious, compared with 20.7% of 120,998 in daylight; seven had unknown light conditions and were excluded from the shares. The gap is calculated before rounding. This comparison isn't adjusted for traffic mix and does not measure risk per mile. The assistant checked the SQL on the 2021–2023 source data and ran 107 offline tests on Linux with Python 3.10.12 on 21 December 2026.

## Map: severity share by local authority
`run_analysis.py` also writes `outputs/ksi_by_authority.png`: every GB local authority coloured by its fatal/serious share, with Wilson intervals behind the colour and a colour scale spanning the full range of the coloured authorities (nothing clipped off the ends).

The pattern is rural against urban: the highest shares are in rural Scotland (Aberdeenshire 62.0%, Highland 55.5%, South Ayrshire 54.9%) and the lowest in city areas (Enfield 10.6%, Bristol 11.2%, Brent 11.6%). Read it with two caveats already in the limits below: there is no exposure data, so this is share among reported collisions, not danger per mile; and Scotland records severity through the CRASH injury-based system, which classifies more casualties as serious than officer judgement did, so part of the Scottish-urban gap is reporting, not roads (DfT guide: https://www.gov.uk/government/publications/guide-to-severity-adjustments-for-reported-road-casualty-statistics/guide-to-severity-adjustments-for-reported-road-casualties-great-britain).

Authorities with fewer than 200 collisions are grey, not dramatic. Collision rows from 2021-2022 that name districts abolished in April 2023 (Cumbria, North Yorkshire, Somerset) are folded into their successor authorities through the ONS 2022-to-2023 lookup; 56 rows carrying DfT's special Heathrow code have no authority to fold into and are left out.

## Who is involved
`run_analysis.py` also joins the DfT casualty and vehicle files and writes two more charts, `outputs/who_fatal_share_by_age.png` and `outputs/who_ksi_by_vehicle.png`. These are descriptive views only: they are never fed to the model, so the leakage controls above are unchanged, and the same Wilson intervals and minimum-count rules apply.

Age. Of the 80,106 people killed or seriously injured in 2021-2023, the share who died rises steeply with age. For casualties over 75 it is 13.6% (95% CI 12.7-14.6); for 11-15 year olds it is 1.9%. A serious injury is about seven times as likely to prove fatal at the oldest ages as at the youngest.

Vehicles. Of the 311,349 reported collisions, 32.3% of those involving a motorcycle were fatal or serious, against 21.6% of those involving a car. Heavy goods vehicles (25.9%) and pedal cycles (25.0%) sit between. A collision counts once per vehicle group involved in it, so a car-motorcycle crash appears in both rows. As everywhere in this project, this is share among reported collisions, not danger per mile travelled. The next section takes that last step.

## Who gets hurt
`run_analysis.py` also writes `outputs/who_hurt_casualty_mix.png`: of everyone killed or seriously injured, which road users are they, split London against the rest of Great Britain (a London borough is a local authority coded E09xxxxx).

The mix is completely different inside and outside the capital. In London, 30.8% of fatal/serious casualties are pedestrians, 26.3% pedal cyclists and 23.0% motorcyclists: four in five people killed or seriously injured are walking, cycling or on a motorcycle, and car or taxi occupants are only 13.6%. In the rest of Great Britain the largest group is car and taxi occupants at 42.1%, with pedestrians 19.6%, motorcyclists 19.8% and cyclists 12.5%. This is the people-level counterpart of the vehicle charts above: what protects you in a crash, and how much of you there is to hit, differ sharply between dense urban roads and everywhere else. Descriptive only, never fed to the model.

## Per mile travelled
`run_analysis.py` also writes `outputs/who_ksi_per_billion_miles.png`: fatal/serious involvement per billion vehicle-miles, joining the DfT road traffic estimates for the same years. This answers the biggest caveat in the sections above, at least for vehicle types at Great Britain level.

Per mile travelled, the gaps are far wider than per collision. Collisions involving a motorcycle were fatal or serious 2,046 times per billion motorcycle-miles (95% Poisson interval 2,015-2,077); for pedal cycles 1,030; for buses and coaches 390. Cars and taxis sit at 81, heavy goods at 61, vans at 45. Riding a motorcycle is around 25 times as likely as driving a car to be involved in a fatal or serious collision per mile. That ordering matches DfT's own published casualty rates, which is a good sanity check on the join.

Honest reading: this is still an involvement rate (a car-motorcycle crash counts once for each group), and the traffic estimates combine cars and taxis, so those two groups are merged. Traffic figures are estimates, most robust at national level; pedal cycle miles include e-bikes and are the least robust column. Same descriptive-only rule: this view is never fed to the model.

## Per mile, mapped
`run_analysis.py` also writes `outputs/ksi_per_mile_by_authority.png`: the same per-mile idea mapped, at the level DfT publishes traffic for - highway authorities (counties, unitary and metropolitan authorities, London boroughs, Scottish and Welsh councils, 206 areas). Districts in two-tier areas are folded up to their county through the ONS LAD-to-county lookup; Cumberland and Westmorland and Furness are combined because DfT published traffic for the historic county of Cumbria in 2021-2022.

The pattern flips the district map's story. Per mile travelled, central London is highest by a distance (City of London 634, Westminster 553, Hackney 490 fatal/serious collisions per billion vehicle-miles) and suburban and rural unitaries are lowest (Bridgend 18, Cardiff 21, West Berkshire 24). Read the two maps together: rural areas have few collisions per mile, but each collision is more often fatal or serious (speeds); dense urban areas have far more collisions per mile, each less often fatal or serious. Risk is roughly the product of the two. The colour scale is sqrt-stretched with true values on the ticks - a linear scale would leave everything outside London one shade.

Two honest wrinkles: urban miles understate how much exposure happens in cities (the denominator counts only motor-vehicle miles, while city collisions often involve people walking or cycling), and DfT's traffic estimates for small areas are less robust than the national figures. Same descriptive-only rule: never fed to the model.

## Three years of change
`run_analysis.py` also writes `outputs/year_trend.png`: the three years kept separate, as severity share of collisions and as KSI per billion vehicle-miles. Every other view in this project pools 2021-2023; this one shows whether pooling hides a trend.

Two different stories emerge. The severity share of reported collisions rose from 22.5% (2021) to 23.9% (2023). But per mile travelled, fatal/serious collisions were essentially flat: 76.5, 77.0 and 75.5 per billion vehicle-miles. 2021 traffic was still COVID-depressed (297.6 billion vehicle-miles against 330.8 in 2023), which is why the per-mile panel is the fairer comparison. The rising serious share is consistent with the recording change already in the limits below: as police forces adopted injury-based reporting through this period, more casualties were classified as serious, so some of that rise is the paperwork, not the roads (the adjusted-severity section below measures how much: a seventh of it). Descriptive only, never fed to the model. The next section measures that recording change directly.

## The recording change, measured
`run_analysis.py` also writes `outputs/recording_change.png`, using the casualty file's own `casualty_injury_based` flag, which says whether a casualty was recorded through an injury-based system (CRASH and similar) or by officer judgement.

The mechanism is visible in the data. Adoption rose from 51.7% of casualties in 2021 to 55.8% in 2023. Casualties recorded through injury-based systems are classified fatal or serious 23.7% of the time (2023), against 17.1% for officer-judgement records - a gap of nearly seven points that persists in every year, while the officer-judgement series stays almost flat. Rising adoption of a system that classifies more casualties as serious mechanically raises the pooled serious share, which is exactly the pattern the trend view showed.

One honest caveat: adoption is not random. Forces adopt at different times, and forces differ in road mix and traffic, so the gap mixes the recording effect with which forces adopted. It is consistent with a recording effect, not proof of one. DfT's own severity-adjustment work (linked in the limits) exists precisely to correct for this. Descriptive only, never fed to the model.

## Urban and rural: severity per collision
`run_analysis.py` also writes `outputs/urban_rural_severity.png` (via `urbanrural.py`), splitting every collision by the DfT urban/rural code.

Rural roads carry a minority of collisions (about a third in 2023: 33,934 rural against 70,312 urban) but they are much more severe: 29.1% of rural collisions were fatal or serious in 2023 against 21.4% of urban ones, a gap of nearly eight points that holds in all three years. The second panel shows why: speed. Within every speed band the rural share is higher, and rural collisions concentrate in the faster bands - over half of rural collisions happen at 60 mph or more, where the fatal/serious share reaches 31.3%, against 22.0% for the rare high-speed urban collision. Even at 30 mph or less, rural is higher (24.1% vs 20.6%), which fits rural roads having fewer pavements, lighting and separation at any speed.

One honest caveat: this is severity per collision, not risk per mile driven. There is no urban/rural split in the traffic exposure data, so nothing here says rural driving is more dangerous per mile - only that when a rural collision is reported, it is more likely to be serious. Descriptive only, never fed to the model.

## Day and night: severity per collision
`run_analysis.py` also writes `outputs/light_conditions.png` (via `lightcond.py`), grouping collisions by the DfT light-conditions code: daylight, darkness with street lights lit, and darkness with no working lighting (unlit or none). "Lighting unknown" and missing codes are dropped, about 2% of collisions.

In 2021-2023, 22.3% of daylight collisions were fatal or serious, against 24.3% in the dark with street lights and 33.8% in the dark on unlit roads (18,291 collisions). Most of the unlit-road collisions are rural (15,310), and rural roads are more severe at any hour, so the second panel splits the two: the pattern holds in both (urban 19.6% daylight vs 27.0% dark unlit; rural 27.8% vs 35.1%), though urban unlit is a small group (2,978) with a wider interval.

One honest caveat: this is severity per collision, not risk per mile. There is no traffic-by-hour data here, so nothing says driving in the dark is more dangerous per mile, and lighting is tangled with speed, road type and who is driving, so it does not show lighting causes the gap. Descriptive only, never fed to the model.

## Weather and road surface: severity per collision
`run_analysis.py` also writes `outputs/weather_severity.png` (via `weather.py`), grouping collisions by the DfT weather and road-surface codes. Groups under 500 collisions and the "other" and "unknown" codes are dropped.

The fatal/serious share moves by only a few points with the weather. In 2021-2023, 23.8% of collisions in fine weather were fatal or serious, against 23.2% in rain, 20.9% in snow, 26.4% in fog or mist and 27.4% in high winds. By surface, 23.4% on dry roads, 24.6% on wet or damp, 21.4% on frost or ice and 21.7% on snow. The small gaps are in both directions: icy and snowy collisions are slightly less severe, which fits slower driving in those conditions, and the snow and fog groups are small (1,508 and 1,312 collisions), so their intervals are wide.

One honest caveat: this is severity per collision, not the chance of a collision. Weather changes how many collisions happen and how people drive, and neither is measured here, so a similar share to dry weather does not mean bad weather is harmless. Descriptive only, never fed to the model.

## Road class: severity per collision
`run_analysis.py` also writes `outputs/road_class_severity.png` (via `roadclass.py`), grouping collisions by the DfT first-road-class code: motorway, A, B, C and unclassified. The few A(M) collisions and missing codes are dropped.

In 2021-2023 the fatal/serious share was highest on B roads (25.7% of 38,800 collisions), then A roads and unclassified roads (both 23.3%), motorways (20.9%) and C roads (18.9%). The second panel splits urban from rural, and most of the picture is rural: rural B roads reach 32.0% and rural A roads 29.4%, against 21.9% and 20.1% for the urban version of each. Motorways are the exception, with almost no urban/rural gap (21.0% rural, 20.5% urban, the urban group being small at 1,645 collisions).

One honest caveat: this is severity per collision, not risk per mile. The traffic data in this project is not split by road class here, so nothing says B roads are the most dangerous per mile driven. Road classes also differ in speed, vehicle mix and how rural they are. Descriptive only, never fed to the model.

## Day of the week: severity per collision
`run_analysis.py` also writes `outputs/weekday_severity.png` (via `weekday.py`), showing reported collisions and the fatal/serious share for each day of the week.

Reported collisions peak on Friday (52,056 in 2021-2023) and are fewest on Sunday (35,196). Severity runs the other way at the weekend: 26.3% of Sunday collisions and 25.4% of Saturday ones were fatal or serious, against 22.0% to 22.9% on weekdays. The pattern holds in each year separately (Sunday 25.3%, 26.8% and 26.9% in 2021, 2022 and 2023, against 21.2% to 23.8% on weekdays), so it is not a pooling artefact.

One honest caveat: this is severity per collision, not risk per mile. Weekends differ in the time of day, the mix of road users and the amount of traffic, none of which is controlled here, so it does not show that the day itself is the cause. Descriptive only, never fed to the model.

## DfT's severity adjustment, compared
`run_analysis.py` also writes `outputs/adjusted_severity.png` (via `adjusted.py`). DfT publishes an adjusted severity for every collision, the probability it would have been slight or serious had it been recorded on the injury-based basis ([guide](https://www.gov.uk/government/publications/guide-to-severity-adjustments-for-reported-road-casualty-statistics/guide-to-severity-adjustments-for-reported-road-casualties-great-britain)). Fatal collisions carry zero for both, and every other collision has the two summing to one, so the adjusted fatal-or-serious probability of a collision is one minus its adjusted slight probability. The project keeps these columns out of the model (leakage); here they are only used to describe.

The adjustment lifts the level, because officer-judgement collisions are rescaled upwards: the 2023 serious share is 23.9% raw and 25.1% adjusted, and for officer-judgement collisions 19.2% raw and 21.7% adjusted. Injury-based collisions are unchanged (28.0% in 2023). But it removes only a small part of the rise. The raw share rose 1.43 points from 2021 to 2023 (22.5% to 23.9%) and the adjusted share rose 1.22 points (23.9% to 25.1%). So the recording change measured in the previous section explains a little of the rise in the serious share, not most of it: the adjusted series still rises. This corrects the earlier wording in "Three years of change", which said the rise is consistent with the recording change; it is, but only for about a seventh of it.

One honest caveat: the adjusted figure is DfT's modelled estimate, not an observation, and only its change over time is comparable with raw. No interval is drawn on it, because it is a probability-weighted average and DfT does not publish its uncertainty. Descriptive only, never fed to the model.

## Casualty mode: how often each road user is badly hurt
`run_analysis.py` also writes `outputs/casualty_mode_severity.png` (via `casualtymode.py`). "Who gets hurt" shows which road users make up the fatal and serious casualties; this view asks the other way round: of everyone hurt in a group, what share was killed or seriously injured?

Across 2021-2023, 32.6% of motorcyclist casualties (49,759) and 30.7% of pedestrian casualties (55,244) were fatal or serious, and 24.5% of pedal cyclists (47,150), against 14.0% of car or taxi occupants (217,455), 16.1% of goods vehicle occupants and 12.9% of bus or coach occupants. The ordering at the top holds in each year separately (pedestrians 29.8%, 30.6% and 31.8%; motorcyclists 32.6%, 33.0% and 32.1% in 2021, 2022 and 2023). Among the fatal-or-serious casualties, the share who died ranges from 1.7% (bus or coach, wide interval, only 6,800 casualties) to 8.7% (goods vehicle occupants).

Honest caveats: casualties are people reported as injured, and minor injuries are probably under-reported more for cyclists and pedestrians than for car occupants, which would push their severity share up. This is severity given a casualty, not risk per mile or per journey, and severity recording changed during these years. Descriptive only, never fed to the model.

## Police forces: recorded severity next to recording practice
`run_analysis.py` also writes `outputs/police_force_recording.png` (via `policeforce.py`). The recording-change section showed nationally that injury-based records are more often classed serious; this view puts each force's reported KSI share of collisions next to the share of its casualties recorded through an injury-based system, in alphabetical order, so it reads as a comparison, not a league table.

The 44 forces differ widely on both measures. Reported KSI share runs from 15.1% (Avon and Somerset) to 41.6% (Scotland, whose collisions all sit under one code and are all injury-based). Adoption is near-binary: 26 forces record almost all casualties through injury-based systems (pooled KSI share 27.1%), 18 record almost none that way (pooled 19.1%), and only Dyfed-Powys (24.3%) and Nottinghamshire (68.7%) sit between. The rank correlation between adoption and recorded severity is +0.29.

Honest reading: recording explains part of the spread, not most of it. The highest shares after Scotland include North Wales (32.9%), Gwent (32.5%) and Durham (35.3%): the Welsh forces record by officer judgement, so their high shares fit rural road mix rather than recording practice, and Durham is injury-based. Equally, fully injury-based West Midlands (19.0%) and Kent (20.2%) sit near the bottom. Adoption is not randomly assigned, so the +0.29 correlation mixes recording with which forces adopted. This is the descriptive picture a multilevel model (in the ideas below) would need to separate. Descriptive only, never fed to the model.

## Calendar months: volume and severity move differently
`run_analysis.py` also writes `outputs/monthly_severity.png` (via `monthly.py`): reported collisions per calendar month next to the share fatal or serious, pooled over 2021-2023.

The two panels tell different stories. Volume is lowest in February (20,487, about two thirds of a peak month) and broadly high from May to November (peaks of 28,722 in June and 28,728 in November). Severity moves the other way: the KSI share is lowest in January (22.0%) and February (22.1%) and climbs to a peak in August (24.8%). The summer peak is not one odd year: the highest month is August in 2021 (24.0%), July in 2022 (25.1%) and August in 2023 (25.5%), and the lowest is a winter month in all three years.

Honest caveats: counts are reported collisions, not adjusted for monthly traffic, so a busy month is not necessarily more dangerous per mile. A plausible driver of the summer severity peak is the traffic mix - more motorcycles, cycles and pedestrians in summer, and the who-gets-hurt view shows their casualties are more often serious. The next section tests that. Severity recording changed over these years, which raises all months together rather than creating the seasonal swing. Descriptive only, never fed to the model.

## Why summer is worse: casualty mix, tested
`run_analysis.py` also writes `outputs/monthly_casualty_mix.png` (via `monthmix.py`), testing the traffic-mix hypothesis from the month view in two parts: the vulnerable-road-user (pedestrian, cyclist, motorcyclist) share of casualties by month, and the KSI share within each road-user group by month.

Both move, but one moves much more. The vulnerable share does rise from 35.0% of casualties in December to 41.5% in June and 41.3% in September. Yet within groups, motorcyclist casualties are far more often serious in summer: 26% in January against 38% in August, while pedal cyclists move only a little (23% to 27%) and pedestrians (around 30%) and car occupants (around 14%) show no season. A shift-share decomposition of the January-to-August rise in casualty-level KSI share (+2.1 points) puts +0.3 points on the changing mix and +1.8 points on within-group severity, mostly motorcyclists. So the summer peak is mostly not that different people get hurt; it is that the same kind of casualty - above all a motorcyclist - is more often badly hurt in summer. One plausible reason is trip mix (longer, faster leisure rides in summer), which the data cannot confirm; it is stated as a possibility, not a finding.

Honest caveats: casualties are people reported as injured, the decomposition is arithmetic on two months rather than a causal estimate, and severity recording changed over the period, raising all months together. Descriptive only, never fed to the model.

## Darkness by road class: the unlit-road jump
`run_analysis.py` also writes `outputs/night_road_class.png` (via `nightroad.py`), crossing the light-conditions view with road class: for each class, the KSI share in daylight, in darkness with street lights lit, and in darkness where lights are unlit or there is no lighting.

Lit darkness is barely worse than daylight on every class (+0.8 to +3.0 points). Unlit darkness is much worse everywhere: motorways 19.4% daylight against 29.6% unlit dark, A roads 22.2% against 36.2% (the highest cell in the view), B roads 24.8% against 35.1%, C roads 18.0% against 30.0%, unclassified 22.3% against 31.3%. The night-time severity premium from the light view is really an unlit-road premium, and it is not confined to one kind of road.

Honest caveats: this is severity of reported collisions, not risk per mile, and unlit roads at night are a selected set - more rural, often faster, with different traffic - so the gap is not the measured effect of street lighting. Night cells are far smaller than daylight cells (C road unlit has 751 collisions against 9,656 in daylight), hence the wider intervals. Severity recording changed over the period. Descriptive only, never fed to the model.

## How many vehicles: the single-vehicle premium
`run_analysis.py` also writes `outputs/vehicle_count_severity.png` (via `vehcount.py`), the descriptive read behind the `number_of_vehicles` model feature: the KSI share of single-, two- and three-or-more-vehicle collisions, urban against rural.

Single-vehicle collisions are the most severe group on both: 29.8% KSI urban and 34.8% rural, against 16.7% and 25.7% for two-vehicle collisions. Rural roads are more severe at every vehicle count, but the single-vehicle premium over two-vehicle collisions is larger on urban roads in points (+13.1 urban, +9.1 rural). Adding a third vehicle raises severity a little over two vehicles in both areas (urban 21.1%, rural 29.0%) without reaching the single-vehicle level.

Honest caveats: this is severity of reported collisions, not risk per mile. Single-vehicle collisions are a selected set - more often on faster roads and more often involving a vulnerable road user - so the premium is not the measured effect of vehicle count itself. Vehicle count includes parked vehicles, and a many-vehicle collision can still injure only one person. Severity recording changed over the period. The view is descriptive; `number_of_vehicles` stays a model feature.

## Reported severity by junction layout

![Bar chart of reported collision severity by junction layout](outputs/junction_severity.svg)

Run `python junction.py` to regenerate this chart and print the group counts. In the 2021-2023 Great Britain data, **16.2%** of reported collisions at roundabouts were fatal or serious (23,466 collisions), compared with **26.7%** away from junctions (128,830 collisions). Mini-roundabouts (17.9%) and slip roads (19.2%) are shown separately.

The [DfT data guide](https://assets.publishing.service.gov.uk/media/6ab2a71d997a4b2950cced58/dft-road-casualty-statistics-road-safety-open-dataset-data-guide-2025.xlsx) explains why this uses `junction_detail_historic`: the converted `junction_detail` merges roundabouts, mini-roundabouts and slip roads into the same code as collisions away from junctions. The historical field preserves those distinctions. Away means not at or within 20 metres of a junction. Unknown layouts are excluded. Bars show shares; whiskers show 95% Wilson intervals.

These are shares of **reported collisions**, not risk per junction or per mile. Traffic volume, speed and road users differ across layouts, so the gap does not show what would happen if a junction were rebuilt. Severity recording also changed over the period. The chart does not change the model. The assistant ran this analysis and 105 offline tests on Linux with Python 3.10 on 16 December 2026.

## Limits you should say out loud
- This is mostly **severity given that a collision was reported**. The per-mile views add exposure for vehicle types and for highway-authority areas, but the speed-limit, road-type and hour views still have no traffic or distance data, so "60 mph rural roads are worst" does not mean those roads are the most dangerous per mile. 70 mph roads show a lower share than 60 mph roads here, which is a reminder that road type and speed limit are tangled together.
- Associations only. Nothing here shows that changing a speed limit would change outcomes.
- The scenario tool is a retrospective illustration, not a forecast and not safety advice.
- Reporting practices and severity classification differ between police forces and change over time. That is not modelled here. Most forces now record severity through injury-based reporting systems (39 of 44 by the end of 2025, per DfT), which classifies more casualties as serious than officer judgement did.
- Three years only; 2020 is excluded because its file format was not checked.

## Ideas to make it yours
Start from the police-force view and fit a multilevel model that separates recording practice from road mix; bring in casualty mode and hospital data to separate collision rate from injury severity further.

## Assistance and attribution
This project was created with the help of an AI assistant (Instinct), which wrote the code, tests and this README from the brief above, and which ran and verified every result quoted here (most recently on 16 December 2026). Say that plainly if asked. Before presenting it, run it, read `roadrisk.py` until you can explain each step, change something and see what breaks. Do not claim analysis you cannot explain.

Data: DfT Road Safety Data, Open Government Licence v3.0. Code: your own to licence as you choose.
