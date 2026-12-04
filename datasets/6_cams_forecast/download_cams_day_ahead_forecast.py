"""Download archived CAMS day-ahead forecasts of total and dust AOD.

CAMS global atmospheric composition forecasts, Atmosphere Data Store,
doi:10.24381/04a0b097 (CC-BY). One NetCDF file per month, saved in this folder.
Months already present are skipped, so an interrupted run resumes when started
again. Each file is about 100 KB.

Main series, forecasts started at 12 UTC and valid 24 h later (2018-2023):
  python download_cams_day_ahead_forecast.py
Night-time sensitivity series, started at 00 UTC (2021-2023):
  python download_cams_day_ahead_forecast.py --init 00:00 --year 2021 --year 2022 --year 2023
To run several downloads in parallel, split by year and months:
  python download_cams_day_ahead_forecast.py --year 2018 --months 1-6

Needs a free ADS account and %USERPROFILE%\\.cdsapirc holding:
  url: https://ads.atmosphere.copernicus.eu/api
  key: <your ADS personal access token>
"""
import argparse, os, sys, calendar

DATASET = "cams-global-atmospheric-composition-forecasts"
OUT = os.path.dirname(os.path.abspath(__file__))
AREA = [38, 40, 32, 47]          # north, west, south, east: station footprint 33.1-37.1 N, 41.0-46.0 E plus halo
VARIABLES = ["total_aerosol_optical_depth_550nm", "dust_aerosol_optical_depth_550nm"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, action="append")
    ap.add_argument("--months", default="1-12", help="e.g. 1-6, 7-12 or 3,4,5")
    ap.add_argument("--leadtime", default="24")
    ap.add_argument("--init", default="12:00", help="forecast start time, UTC")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    years = args.year or list(range(2018, 2024))

    try:
        import cdsapi
    except ImportError:
        sys.exit("pip install 'cdsapi>=0.7.2'")

    rc = os.path.join(os.path.expanduser("~"), ".cdsapirc")
    if os.path.exists(rc):
        txt = open(rc).read()
        if "/api/v2" in txt or "api/v2" in txt:
            print("WARNING: .cdsapirc points at the retired /api/v2 endpoint.")
            print("         Change the url line to: https://ads.atmosphere.copernicus.eu/api")
    else:
        print("WARNING: no %s found." % rc)

    os.makedirs(args.out, exist_ok=True)
    client = cdsapi.Client()
    months = set()
    for part in args.months.split(","):
        a, _, b = part.partition("-")
        months.update(range(int(a), int(b or a) + 1))
    todo = [(y, m) for y in years for m in sorted(months) if 1 <= m <= 12]
    done = 0
    for y, m in todo:
        last = calendar.monthrange(y, m)[1]
        tag = "" if args.init == "00:00" else "%sz_" % args.init[:2]
        target = os.path.join(args.out, "cams_fc_%s%s_%04d%02d.nc" % (tag, args.leadtime, y, m))
        if os.path.exists(target) and os.path.getsize(target) > 10000:
            print("skip   %s" % os.path.basename(target)); done += 1; continue
        print("get    %s" % os.path.basename(target), flush=True)
        request = {
            "variable": VARIABLES,
            "date": "%04d-%02d-01/%04d-%02d-%02d" % (y, m, y, m, last),
            "time": [args.init],
            "leadtime_hour": [str(args.leadtime)],
            "type": ["forecast"],
            "data_format": "netcdf",
            "area": AREA,
        }
        tmp = target + ".part"
        try:
            client.retrieve(DATASET, request, tmp)
            os.replace(tmp, target)
            done += 1
        except Exception as e:
            if os.path.exists(tmp):
                os.remove(tmp)
            print("FAILED %04d-%02d: %s" % (y, m, str(e)[:160]))
            print("       run the script again to retry this month")
    print("\n%d of %d months present in %s" % (done, len(todo), os.path.abspath(args.out)))


if __name__ == "__main__":
    main()
