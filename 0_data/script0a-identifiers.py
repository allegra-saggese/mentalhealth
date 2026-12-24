#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
script0a-identifiers.py -- county identifiers and population (stage 0).

Three sections, each independent of the other two apart from the FIPS key:
  1. FIPS key: county-year list of 5-digit FIPS codes with names, 1990-2024.
  2. Population: Census county population estimates, 1990-2024, merged to the
     FIPS key. Population is a measurement (an estimate with its own error and
     revisions between vintages), not an identifier; it sits here because the
     same Census county files supply both the key and the estimates.
  3. NCHS urban-rural class: the 2023/2013/2006/1990 NCHS scheme expanded to an
     annual county panel, 2000 onward.

Inputs  (db_data/raw): population/, fips/, nchs/NCHSurb-rural-codes.csv
Outputs (db_data/clean), the descriptors script0b, script0l (FSIS fill), script0f and
script2a look for:
  {date}_fips_full.csv, {date}_population_full.csv, {date}-rural-key.csv
Run order: first script of stage 0. Run: PYTHONHASHSEED=0 python3 0_data/script0a-identifiers.py

Created 2025-07-30 (FIPS, population); NCHS section merged from script0e-nchs-urban.py.
"""

# ----------------------- SET UP : set repos / outputs  -------------------- -#


# load packages and workspaces
from collections import Counter
import sys
import json
import time
import urllib.error
from urllib.parse import urlencode
from urllib.request import urlopen, Request

# the shared modules (packages.py, functions.py) are in lib/ at the top of the repository
import os
lib_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib")
if lib_dir not in sys.path:
    sys.path.insert(0, lib_dir)

import functions       
import packages         

print("functions file:", functions.__file__)
print("packages file:",  packages.__file__) 

from functions import *
from packages import *

# other folders
inf = os.path.join(db_data, "raw") # input 
outf = os.path.join(db_data, "clean") # output
today_str = date.today().strftime("%Y-%m-%d") # date stamp for all three outputs



# ======================= SECTION 1 : FIPS KEY (parts 1-3) =========================== #

# ----------------------- DATA PART 1 : LOAD FIPS DATA  -------------------- -#

## UPLOAD ALL CENSUS DATA - all years, raw, matching the folder name (population)
rawpop = os.path.join(inf, "population")
file_list = sorted(
    glob.glob(os.path.join(rawpop, "*.csv")) +
    glob.glob(os.path.join(rawpop, "*.txt"))
)

dfs = []
pop_sources = {}

# loop read in of files 
for file in file_list:
    try:
        df = read_csv_with_fallback(file)
    except Exception as e:
        print(f"Failed to read {file}: {e}")
        continue
    dfs.append(df)
    pop_sources[os.path.basename(file).lower()] = df


# apply 
df_pop_2024 = pick_source_by_fragment(pop_sources, "cc-est2024-agesex-all")
df_pop_2000s = pick_source_by_fragment(pop_sources, "cc-est00int-tot")
df_pop_2010s = pick_source_by_fragment(pop_sources, "cc-est2010-2020")
df_pop_1990s = pick_source_by_fragment(pop_sources, "cc-est-1990-2000")
    
## UPLOAD ALL FIPS DATA 
rawfips = os.path.join(inf, "fips")
fipsfiles = glob.glob(os.path.join(rawfips, "foruse_*.txt")) # all .txt 


# identify which type of separator exists for each file  (tab, comma, etc.)
pipe_files, comma_files, ws_files = [], [], []
for p in fipsfiles:
    d = sniff_delimiter(p)
    if d == "pipe":
        pipe_files.append(p)
    elif d == "comma":
        comma_files.append(p)
    else:
        ws_files.append(p)


# load each bucket (three separate lines/loops)
# whitespace (or fixed-width) files (2000)
ws_dfs = []
for p in ws_files:
    try:
        df = pd.read_fwf(p)  # often best for space-aligned reports
        if df.shape[1] <= 1:  # fallback if not fixed-width
            df = pd.read_table(p, delim_whitespace=True, engine="python")
    except Exception:
        df = pd.read_table(p, delim_whitespace=True, engine="python")
    df["source_file"] = os.path.basename(p)
    ws_dfs.append(df)

# manually check each panel within the fips compendium
fips_00 = ws_dfs[0]
fips_00.columns.tolist()
fips_00[["fips", "county"]] = fips_00["FIPS\t\t countyname"].str.strip().str.split(r"\s+", n=1, expand=True)



# ----------------------- DATA PART 2 : CLEAN UP FIPS DATAFRAMES  -------------------- -#

fips_00 = fips_00.drop(columns=["FIPS\t\t countyname", "Unnamed: 1", "source_file"])    
fips_00["state_code"] = fips_00["fips"].astype(str).str[:2]
fips_00["county_code"] = fips_00["fips"].astype(str).str[-3:]

# create year col + dupe data for each year where its applicable 
fips_00_expanded = expand_years_cross(fips_00, range(2000, 2010))

# manual creation of the 1990 codes given the states similarities 
fips_90 = fips_00


# manual changes, REASON: see source data for differences from 1990 to 2000 census
fips_90["fips"] = fips_90["fips"].replace(12025, 12086)
fips_90["county_code"] = fips_90["county_code"].replace(25, 86)
fips_90["county"] = fips_90["county"].replace("Miami-Dade County", "Dade County")


# add in counties that were merged/lost for the 2000 census - from manual review
new_row1 = {
    "FIPS": 30113,
    "state_code": 30,
    "county_code": 113,
    "county": "Yellowstone National Park County"
}

new_row2 = {
    "FIPS": 51780,
    "state_code": 51,
    "county_code": 780,
    "county": "South Boston"
}

fips_90 = pd.concat([fips_90, pd.DataFrame([new_row1, new_row2])], ignore_index=True)
# add the years
fips_90_expanded = expand_years_cross(fips_90, range(1990, 2000))


# upload the comma file (fips from 2010)
if not comma_files:
    raise FileNotFoundError("No comma-delimited 2010 FIPS file found in raw/fips")
comma_2010 = [p for p in comma_files if "2010" in os.path.basename(p).lower()]
comma_target = comma_2010[0] if comma_2010 else comma_files[0]
# Town names such as "District 1, Orleans" contain a comma, so those lines have an extra field. Keep the first 7 fields: the state and county
# codes come first and the town name is dropped below. (Until 2026-12-24 these lines were skipped, which lost 31 counties; decision D-96.)
fips_10 = pd.read_table(comma_target, sep=",", engine="python", encoding="latin1", on_bad_lines=lambda fields: fields[:7])


# generate the FIPS code by merging state code + county code;  with year, standardizing format 
generate_fips(fips_10, state_col="STATEFP", city_col="COUNTYFP")

# collapse on subfips because I want to eliminate this categorization
fips_10 = fips_10.drop(columns=['COUSUBFP', 'COUSUBNAME', 'FUNCSTAT'], errors='ignore')
fips_10 = fips_10.drop_duplicates(subset='FIPS_generated', keep='first')


# add years into the dataframe with empty columns
fips_10_expanded = expand_years_cross(fips_10, range(2010, 2020))
 

# pipe-delimited files (2020)
pipe_dfs = []
for p in pipe_files:
    try:
        df = read_csv_with_fallback(p, sep="|", engine="python")
    except Exception as e:
        print(f"Failed to read {p}: {e}")
        continue
    df["source_file"] = os.path.basename(p)
    pipe_dfs.append(df)
    
fips_20 = pipe_dfs[0]
generate_fips(fips_20, state_col="STATEFP", city_col="COUNTYFP")
fips_20 = fips_20.drop(columns=["source_file"]) 

# similar to fips_10 drop subfips! 
fips_20 = fips_20.drop(columns=['COUSUBFP', 'COUSUBNAME', 'FUNCSTAT'], errors='ignore')
fips_20 = fips_20.drop_duplicates(subset='FIPS_generated', keep='first')

  
# add years into the dataframe with empty columns
fips_20_expanded = expand_years_cross(fips_20, range(2020, 2025))

# change county, state code colnames to ensure merge works 
fips_90_expanded.columns.tolist()
fips_90_expanded.drop(columns=["FIPS"], inplace=True) # empty col to drop
fips_00_expanded.columns.tolist()
fips_10_expanded.columns.tolist()
fips_20_expanded.columns.tolist()

# standard cleaning - make lower case
fips_10_expanded.columns = fips_10_expanded.columns.str.lower()
fips_20_expanded.columns = fips_20_expanded.columns.str.lower()

# rename columns with underscore - for standardization in the future 
fips_10_expanded = fips_10_expanded.rename(columns={
    "statefp": "state_code",
    "countyfp": "county_code",
    "countyname": "county",
    "fips_generated": "fips"
})

fips_20_expanded = fips_20_expanded.rename(columns={
    "statefp": "state_code",
    "countyfp": "county_code",
    "countyname": "county",
    "fips_generated": "fips"
})

# BEFORE MERGE - make sure the same count of cols + col types 
fips_10_expanded = fips_10_expanded.drop(columns=['state'], errors='ignore')
fips_20_expanded = fips_20_expanded.drop(columns=['state', 'cousubns', 'classfp'], errors='ignore')

# standardize col types
for df in [fips_90_expanded, fips_00_expanded, fips_10_expanded, fips_20_expanded]:
    df['fips'] = pd.to_numeric(df['fips'], errors='coerce')
    df['year'] = pd.to_numeric(df['year'], errors='coerce')
    df['state_code'] = df['state_code'].astype(str) # no pad
    df['county_code'] = df['county_code'].astype(str) # no pad 
    df['county'] = df['county'].astype(str)


# combine all FIPS YEAR DATA FRAMES INTO ONE PANEL
fips_annual_full = pd.concat([fips_90_expanded, fips_00_expanded, 
                              fips_10_expanded, fips_20_expanded],
                             axis=0, join="outer", ignore_index=True)




# ----------------------- DATA PART 3 : QUALITY ASSURANCE  -------------------- -#
# QA: find out which year <> county/state combos were missing 


# quick sense check on fill rate 
missing_pct = fips_annual_full.isna().mean() * 100
print(missing_pct)

rows_with_missing = fips_annual_full.isna().any(axis=1).sum()
print(rows_with_missing) # 20 are missing at least one value 
df_missing = fips_annual_full[fips_annual_full.isna().any(axis=1)]


# manually add in the missing fips --- its given by census.gov file 
# https://www2.census.gov/programs-surveys/popest/geographies/1990-2000/90s-fips.txt
mt_fips = 30113
boston_fips = 51780 
# testing on sliced df
df_missing.loc[df_missing['county'].str.contains('Yellowstone', case=False, na=False), 'fips'] = mt_fips
df_missing.loc[df_missing['county'].str.contains('Boston', case=False, na=False), 'fips'] = boston_fips

# do in main 
fips_annual_full.loc[
    fips_annual_full['fips'].isna() & 
    fips_annual_full['county'].str.contains('Yellowstone', case=False, na=False),
    'fips'
] = mt_fips

fips_annual_full.loc[
    fips_annual_full['fips'].isna() & 
    fips_annual_full['county'].str.contains('Boston', case=False, na=False),
    'fips'
] = boston_fips
# recheck missing percentage and its zero! move on 


# remove state-level rows (keeping DC), standardize keys, and normalize DC FIPS
fips_annual_full_v2 = drop_state_level_rows_except_dc(fips_annual_full)
fips_annual_full_v2 = standardize_county_identifiers(fips_annual_full_v2, fips_as_string=False)
fips_annual_full_v2 = normalize_dc_fips(fips_annual_full_v2, fips_value="11001")
fips_annual_full_v2 = filter_to_us_state_codes(fips_annual_full_v2)


# drop historical state-level DC key if present
fips_annual_full_v2 = fips_annual_full_v2[fips_annual_full_v2["fips"] != 11000].copy()

# dedupe and reindex
fips_annual_full_v2 = (
    fips_annual_full_v2
    .sort_values(["year", "fips"])
    .drop_duplicates(["fips", "year"], keep="first")
    .reset_index(drop=True)
)

# every year must list all US counties: 3,141 to 3,144, depending on the year's boundaries
counties_per_year = fips_annual_full_v2.groupby("year")["fips"].nunique()
assert counties_per_year.between(3141, 3144).all(), f"county list incomplete:\n{counties_per_year[~counties_per_year.between(3141, 3144)]}"

# stash for population merges below
fips_for_pop = fips_annual_full_v2[["fips", "county", "state_code", "county_code", "year"]].copy()


# export clean data
clean_fips_df = f"{today_str}_fips_full.csv"
out_path = os.path.join(outf, clean_fips_df)

## export to csv in clean folder
fips_annual_full_v2.to_csv(out_path, index=False)

# clean up (remove interim data)
del fips_00, fips_00_expanded, fips_10, fips_10_expanded, fips_20 
del fips_20_expanded, fips_90, fips_90_expanded, fips_annual_full
del fips_annual_full_v2, missing_pct, mt_fips, new_row1, new_row2, rawfips
del rows_with_missing, boston_fips


# ======================= SECTION 2 : POPULATION (parts 4-5) ========================= #

# ----------------------- DATA PART 4 : CENSUS POPULATION DATA  -------------------- -#
# Now we add the population data into the fips data for the final key 


## INVESTIGATE COLUMNS ACROSS DISAGGREGATED DFs for patterns 
col_lists = [
    df_pop_2024.columns.tolist(),
    df_pop_2000s.columns.tolist(),
    df_pop_2010s.columns.tolist(),
    df_pop_1990s.columns.tolist(),
]

print(len(df_pop_2024.columns))  # 2024 agesex
print(len(df_pop_2000s.columns)) # 2000-2010
print(len(df_pop_2010s.columns)) # 2010-2020
print(len(df_pop_1990s.columns)) # 1990-2000 text


# issue - only one col in the 1990-2000 data, need to separate by spaces
df_pop_1990s.head(50)
raw_col = df_pop_1990s.iloc[:, 0]
raw_header = df_pop_1990s.columns[0]  # example: "FIPS  STATE_NAME   TOTAL_ HEAD COUNT  AVG_WEIGHT"
new_colnames = raw_header.strip().split()
new_colnames = [name.replace(" ", "") for name in new_colnames]

# split each row on any whitespace (handles multiple spaces)
split_data = raw_col.str.split(expand=True)

# replace the df in place
df_pop_1990s = split_data
df_pop_1990s.columns = new_colnames
print(df_pop_1990s.head())
print(len(df_pop_1990s.columns))  # now 10 cols 


# standardize col names to lower case and remove white spaces
for d in [df_pop_2024, df_pop_2000s, df_pop_2010s, df_pop_1990s]:
    d.columns = d.columns.str.lower().str.replace(r'[\s\-]+', '', regex=True)

# create sets of column names
colsets = [set(df.columns) for df in [df_pop_2024, df_pop_2000s, df_pop_2010s, df_pop_1990s]]
common_cols = set.intersection(*colsets) # print common cols 
print(f"Columns common to all dfs: {len(common_cols)}")
print(common_cols)

# manual review of the columns 
all_cols = set.union(*colsets) # get all unique cols 
print("Total unique columns across all:", len(all_cols)) # 291 total unique 

# count of columns 
all_columns = [col for colset in colsets for col in colset]
col_counts = Counter(all_columns)

# convert to df, sort 
col_presence = pd.DataFrame.from_dict(col_counts, orient="index", columns=["count"])
col_presence = col_presence.reset_index().rename(columns={"index": "column"})
col_presence = col_presence.sort_values(by="count", ascending=False)
print(col_presence) 
# 2000-2020 (dfs[1] = 2010, dfs[2] = 2020, dfs[0] = 2000, data is in wide format, need to convert to long 


# clean up enviro for reducing space 
del all_cols, all_columns, col_counts, col_lists, col_presence,     
del ws_dfs, ws_files


# ----------------------- DATA PART 5 : REPEAT POP DATA  -------------------- -#

# 1990-2000 DATA:
df1990s = df_pop_1990s.copy()
print(df1990s.dtypes) # check col types 
df1990s.columns = df1990s.columns.str.lower() # make all lower 

# need to combine to make one aggregate census estimate (as opposed to disagg by race)
cols_to_sum = [col for col in df1990s.columns if col.startswith("nh_") or col.startswith("h_")]
df1990s[cols_to_sum] = df1990s[cols_to_sum].apply(pd.to_numeric, errors="coerce")
df1990s["pop"] = df1990s[cols_to_sum].sum(axis=1)

df1990s[cols_to_sum].apply(lambda x: x.unique()) # check rows 

# create percentage cols 
for col in cols_to_sum:
    new_col = f"percent_{col.lower()}"
    df1990s[new_col] = df1990s[col] / df1990s["pop"]


# make sep dataframe w/ demographics
demo_cols = [col for col in df1990s.columns if col.startswith("nh_") 
             or col.startswith("h_") 
             or col.startswith("percent")]

df1990s_disaggregated = df1990s.copy() # save a copy of the DF with disagg b/f removing for merge 
df1990s.drop(columns=demo_cols, inplace=True) # drop demo data from main DF 

# pad fips 
df1990s["fips"] = df1990s["fips"].astype(str).str.zfill(5)

# merge with fips county name data
sub_cols = ["fips", "county", "state_code", "county_code", "year"]
fips_sub = fips_for_pop[sub_cols].copy()

fips_sub['fips'] = fips_sub['fips'].astype(int) # set type
df1990s['fips'] = df1990s['fips'].astype(int) # set type as the same for fips
fips_sub['year'] = fips_sub['year'].astype(int)
df1990s['year'] = df1990s['year'].astype(int)

# use fips data to merge in state, county information 
df1990s_full = df1990s.merge(fips_sub, on=["fips", "year"], how="inner")  
df1990s_full = df1990s_full.rename(columns={"pop": "population"})
df1990s_full["fips"] = df1990s_full["fips"].astype(str).str.zfill(5)

print(df1990s_full.shape)


##2000-2010 DATA:
df2000 = df_pop_2000s.copy()

# make wide to long
year_cols = [col for col in df2000.columns if re.search(r"20\d{2}$", col)]
manual_cols = ["census2010pop"] # census pop not meeting the re.search method, manual add 
year_cols = list(set(year_cols + manual_cols)) # combine and update

df2000_long = pd.melt(
    df2000,
    id_vars=[col for col in df2000.columns if col not in year_cols],
    value_vars=year_cols,
    var_name="raw_year_col",
    value_name="value"
)

df2000_long["year"] = df2000_long["raw_year_col"].str.extract(r"(20\d{2})").astype(int)

# drop estimate for 2000 and 2010 (where we have base est, census data)
df2000_long = df2000_long[~df2000_long["raw_year_col"].isin(["popestimate2000", "popestimate2010"])]

# rename pop column, drop unneccessary cols, create FIPS code
df2000_long = df2000_long.rename(columns={
    "value": "population",
})
df2000_long = df2000_long.drop(columns=["raw_year_col", "sumlev"])
generate_fips(df2000_long, state_col="state", city_col="county")

df2000s = df2000_long.copy()
df2000s.columns = df2000s.columns.str.lower() # making lower case again 
df2000s["state"] = df2000s["state"].astype(str).str.zfill(2) # pad 
df2000s["county"] = df2000s["county"].astype(str).str.zfill(3) # pad 


df2000s_cleannames = df2000s.rename(columns={
    "stname": "state",
    "ctyname": "county",
    "state": "state_code",
    "county": "county_code",
    "fips_generated": "fips"
})

# drop state-only observations
before = len(df2000s_cleannames)
df2000s_cleannames = df2000s_cleannames[df2000s_cleannames["county"] != df2000s_cleannames["state"]]
dropped = before - len(df2000s_cleannames)
print("Rows dropped:", dropped)

# FINAL OUTPUT for 2000s POP DATA
df2000s_full = df2000s_cleannames


##2010-2020 DATA:
df2010 = df_pop_2010s.copy()

id_cols = ["state", "county", "division", "region", "stname", "ctyname"]
cols_to_keep = id_cols + [col for col in df2010.columns if col.startswith("popestimate")]
df2010 = df2010[cols_to_keep]

years_c = [col for col in df2010.columns if re.search(r"20\d{2}$", col)]

df2010_long = pd.melt(
    df2010,
    id_vars=[col for col in df2010.columns if col not in years_c],
    value_vars=years_c,
    var_name="raw_year_col",
    value_name="value"
)

# standardize colnames
df2010_long["year"] = df2010_long["raw_year_col"].str.extract(r"(20\d{2})").astype(int)
generate_fips(df2010_long, state_col="state", city_col="county")
df2010_long.columns = df2010_long.columns.str.lower()


df2010_full = df2010_long.rename(columns={
    "stname": "state",
    "ctyname": "county",
    "state": "state_code",
    "county": "county_code",
    "fips_generated": "fips",
    "value": "population"
})


df2010_full = df2010_full.drop(columns=["raw_year_col"])

# drop 2010 data as previous census has this data 
df2010_full = df2010_full[df2010_full["year"] != 2010]

# drop state only observations 
before2 = len(df2010_full)
df2010_full = df2010_full[df2010_full["county"] != df2010_full["state"]]
dropped2 = before2 - len(df2010_full)
print("Rows dropped:", dropped2)

# FINAL OUTPUT for 2010s DATA 
df2010_full_v2 = df2010_full.copy()

# 2021-2024 DATA from cc-est2024-agesex-all
df2024 = df_pop_2024.copy()
df2024 = df2024[df2024["sumlev"] == 50].copy()
df2024["year"] = pd.to_numeric(df2024["year"], errors="coerce").map(YEAR_CODE_2024_MAP)
df2024 = df2024.dropna(subset=["year"]).copy()
df2024["year"] = df2024["year"].astype(int)
generate_fips(df2024, state_col="state", city_col="county")


# standardize var names for hte merge 
df2024_full = df2024.rename(columns={
    "stname": "state",
    "ctyname": "county",
    "state": "state_code",
    "county": "county_code",
    "FIPS_generated": "fips",
    "fips_generated": "fips",
    "popestimate": "population"
})

# fill strings 
df2024_full["state_code"] = df2024_full["state_code"].astype(str).str.zfill(2)
df2024_full["county_code"] = df2024_full["county_code"].astype(str).str.zfill(3)
df2024_full = df2024_full[df2024_full["state_code"].isin(US_STATE_CODES)].copy()
df2024_full = df2024_full[df2024_full["fips"].astype(str).str.len() == 5].copy()

# keep only columns shared with annual panel
keep_2024 = [c for c in df2010_full_v2.columns if c in df2024_full.columns]
df2024_full = df2024_full[keep_2024].copy()



# ----------------------- DATA PART 5: MERGE FIPS / POPS  -------------------- -#


# sort columns (alphabetical) for easier comparison
df1990s_full = df1990s_full[sorted(df1990s_full.columns)]
df2000s_full = df2000s_full[sorted(df2000s_full.columns)]
df2010_full_v2 = df2010_full_v2[sorted(df2010_full_v2 .columns)]
df2024_full = df2024_full[sorted(df2024_full.columns)]


# for 1990s data - get state code 
state_key = df2010_full[["state_code", "state"]].drop_duplicates(subset="state_code")
state_key["state_code"] = state_key["state_code"].astype(str).str.zfill(2) # pad 
new_row = {"state_code": "11", "state": "District of Columbia"} # manually add DC 
state_key = pd.concat([state_key, pd.DataFrame([new_row])], ignore_index=True)

df1990s_full["state_code"] = df1990s_full["state_code"].astype(str) # make both string
state_key["state_code"] = state_key["state_code"].astype(str) # make both string
# merge
df1990s_full = df1990s_full.merge(state_key, on="state_code", how="left")


# check all columns for the rowbind 
df1990s_full.columns.tolist()
df2000s_full.columns.tolist()
df2010_full_v2.columns.tolist()


# concanate all population data 
full_pop_df = pd.concat([df1990s_full, df2000s_full, df2010_full_v2, df2024_full], ignore_index=True, sort=False)

full_pop_df = standardize_county_identifiers(full_pop_df, fips_as_string=True)
full_pop_df["population"] = pd.to_numeric(full_pop_df["population"], errors="coerce")

# normalize DC and keep US-only scope
full_pop_df = normalize_dc_fips(full_pop_df, fips_value="11001")
full_pop_df = filter_to_us_state_codes(full_pop_df)
full_pop_df = full_pop_df[full_pop_df["fips"] != "11000"].copy()
full_pop_df = full_pop_df.dropna(subset=["fips", "year"]).copy()
full_pop_df = full_pop_df.sort_values(["fips", "year"]).drop_duplicates(["fips", "year"], keep="last")

# quick QA to see if we have any loss at the year - level 
numeric_cols = full_pop_df.select_dtypes(include=[np.number])
ranges = numeric_cols.agg(['min', 'max']).T

# unique counts
unique_counts = {
    "state_code_unique": full_pop_df["state_code"].nunique(),
    "county_code_unique": full_pop_df["county_code"].nunique()
}

# missing stats, i.e. did the merge break down 
missing_pct = full_pop_df.isna().mean() * 100
rows_with_3plus_missing = (full_pop_df.isna().sum(axis=1) >= 3).sum()

print("Numeric column ranges:\n", ranges)
print("\nUnique counts:\n", unique_counts)
print("\n% missing per column:\n", missing_pct)
print(f"\nRows with ≥3 missing: {rows_with_3plus_missing}")

# only rows with missing data are those without info on region and division
# but strangely - there are 101 state codes --- need to investigate this 
print(full_pop_df["state_code"].unique()[:50])  # sample of unique entries - beginning 
print(full_pop_df["state_code"].unique()[50:])  # sample of unique entries - end 
print("\nData types:", full_pop_df["state_code"].dtype)
# re-ran QA and now we should have 51 unique codes (50 states + DC)




# Final step: EXPORT TO CSV IN THE CLEAN FOLDER 
clean_pop_df = f"{today_str}_population_full.csv"
poppath = os.path.join(outf, clean_pop_df)
full_pop_df.to_csv(poppath, index=False)

# ======================= SECTION 3 : NCHS URBAN-RURAL CLASS ========================= #
# Logic moved unchanged from script0e-nchs-urban.py; only the input folder variable is
# renamed (nchs_in) because `inf` already means db_data/raw in this script.

nchs_in = os.path.join(inf, "nchs")
csv_path = os.path.join(nchs_in, "NCHSurb-rural-codes.csv")

# read with encoding fallback
df = read_csv_with_fallback(csv_path)

# ----------------------- NCHS PART 1: CLEANING -------------------- -#

# clean up columns w/ text string and rename cols for clarity 
df.columns = df.columns.str.lower().str.strip()
df = df.rename(columns={
    "stfips": "state_fips_code",
    "ctyfips": "county_code",
    "st_abbrev": "state_abbrev",
    "ctyname": "county_name",
    "cbsatitle": "cbsa_title",
    "cbsapop": "cbsa_pop",
    "ctypop": "county_pop",
    "code2023": "nchs_code_2023",
    "code2013": "nchs_code_2013",
    "code2006": "nchs_code_2006",
    "code1990": "nchs_code_1990",
})


# generate 5-digit FIPS (functions.generate_fips creates column "FIPS_generated")
df = generate_fips(df, state_col="state_fips_code", city_col="county_code")
if "FIPS_generated" in df.columns and "fips_generated" not in df.columns:
    df = df.rename(columns={"FIPS_generated": "fips_generated"})

# numeric columns
num_cols = ["cbsa_pop", "county_pop", "nchs_code_2023", "nchs_code_2013", "nchs_code_2006", "nchs_code_1990"]
for c in num_cols:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")

# build long panel
code_cols = ["nchs_code_2023", "nchs_code_2013", "nchs_code_2006", "nchs_code_1990"]
year_map = {
    "nchs_code_2023": 2023,
    "nchs_code_2013": 2013,
    "nchs_code_2006": 2006,
    "nchs_code_1990": 1990,
}

panel = df.melt(
    id_vars=[
        "fips_generated",
        "state_fips_code",
        "county_code",
        "state_abbrev",
        "county_name",
        "cbsa_title",
        "cbsa_pop",
        "county_pop",
    ],
    value_vars=code_cols,
    var_name="nchs_version",
    value_name="nchs_code",
)

panel["year"] = panel["nchs_version"].map(year_map).astype("Int64")
panel["nchs_code"] = pd.to_numeric(panel["nchs_code"], errors="coerce").astype("Int64")


# ----------------------- NCHS PART 2: FILTER BY URBAN / NON URBAN  -------------------- -#
# NCHS labels (standard 6-level scheme)
label_map = {
    1: "Large central metro",
    2: "Large fringe metro",
    3: "Medium metro",
    4: "Small metro",
    5: "Micropolitan",
    6: "Noncore",
}
panel["nchs_label"] = panel["nchs_code"].map(label_map).astype("string")

# binary flag: 0 for large central/fringe metro, 1 otherwise
panel["non_large_metro"] = 1
panel.loc[panel["nchs_code"].isin([1, 2]), "non_large_metro"] = 0

# drop rows without codes
panel = panel.dropna(subset=["nchs_code"]).copy()
panel = panel.sort_values(["fips_generated", "year"])

# expand to discrete annual panel using most recent base year
def expand_years(df, base_year, start_year, end_year):
    base = df[df["year"] == base_year].copy()
    frames = []
    for y in range(start_year, end_year + 1):
        frames.append(base.assign(year=y))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=df.columns)

panel_expanded = pd.concat(
    [
        expand_years(panel, 1990, 1990, 2005),
        expand_years(panel, 2006, 2006, 2012),
        expand_years(panel, 2013, 2013, 2022),
        expand_years(panel, 2023, 2023, 2023),
    ],
    ignore_index=True,
)

# drop years before 2000
panel_expanded = panel_expanded[panel_expanded["year"] >= 2000].copy()
panel_expanded = panel_expanded.sort_values(["fips_generated", "year"])


# ----------------------- NCHS PART 3: EXPORT   -------------------- -#

panel_path = os.path.join(outf, f"{today_str}-rural-key.csv")

panel_expanded.to_csv(panel_path, index=False)

print("Saved:", panel_path)
