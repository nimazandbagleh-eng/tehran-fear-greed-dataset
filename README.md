# Tehran Fear and Greed Dataset

Daily fear and greed index for the Tehran Stock Exchange, built from raw
market data. Raw inputs start at the beginning of 1403 so that the first
published rows, from the beginning of 1404, already have the 125-day and
52-week lookback windows the components need.

## Method

The six components follow Rostami Noroozabad et al. (2024), *Measuring Fear
and Greed Index in Stock Market: Evidence from the Tehran Stock Exchange*,
Financial Research Journal 26(2), 391-414.
DOI: 10.22059/FRJ.2023.365536.1007511

1. Momentum: TEDPIX minus its 125-day moving average.
2. Stock price strength: number of symbols at their 52-week high minus the
   number at their 52-week low.
3. Stock price breadth: total volume of rising symbols minus total volume
   of falling symbols.
4. Call/put ratio: call option volume divided by put option volume.
5. Market volatility: minus the ratio of 52-week realised volatility to
   its previous-day value.
6. Safe-haven demand: 30-day TEDPIX return minus 30-day gold return.

Each component is scaled to 0-100 with a trailing two-year min-max window
that only uses past data, so the series can be used for prediction without
look-ahead bias. The index is the mean of the available component scores;
`components_used` records how many went into each row. Labels use the
article's bands: 0-25 extreme fear, 25-45 fear, 45-55 neutral, 55-75
greed, 75-100 extreme greed.

## Data sources

- TEDPIX history and adjusted daily prices and volumes for all symbols:
  TSETMC, through [pytse-client](https://pypi.org/project/pytse-client/).
- Gold: daily series exported from TGJU, saved as `data/raw/gold.csv`
  with columns `date,gold`.
- Options: daily call and put volumes saved as `data/raw/options.csv`
  with columns `date,call_volume,put_volume`, collected with
  [iran-bourse-mcp](https://github.com/msmahdinejad/iran-bourse-mcp).

Gold and options are optional inputs. Without them the index is built from
the remaining components and the missing scores stay empty.

## Run

Needs an Iranian IP, since TSETMC rejects foreign addresses. CPU only;
the download is the slow part, the computation takes seconds.

```powershell
uv pip install pytse-client pandas pyarrow --python .venv\Scripts\python.exe
python build_dataset.py
```

Outputs land in `data/processed/` as Parquet and CSV. Re-running with
`--skip-download` rebuilds the dataset from the cached raw files.

## Columns

`date`, `tedpix`, `symbols`, the six raw components, the six 0-100
component scores, `components_used`, `fear_greed`, `label`.
