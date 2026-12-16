---
doc_id: SYN-14
title: Sensor Data Quality Checks
source: Self-written synthetic document for the MachineMind project
license: Original work by the project author (synthetic); same license as the repository
url: n/a (synthetic document)
version: 2026-12
machine_type: general
equipment_model: n/a
doc_type: synthetic
---
# Sensor Data Quality Checks
## Units
Temperatures in Kelvin and Celsius differ by about 273 degrees, so a file in the wrong unit will look wildly abnormal. Torque, speed and wear also have defined units; confirm them before analysis.
## Common data problems
Missing values, duplicated rows, values outside physically possible ranges, stuck sensors repeating the same value, unexpected text in numeric columns and inconsistent column names are common.
## Handling
Validate files before analysis. Reject or flag bad rows with a clear message, and never silently fill in values for safety-relevant analysis.
