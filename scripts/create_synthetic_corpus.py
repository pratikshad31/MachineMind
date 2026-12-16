
"""Create 14 synthetic maintenance documents for MachineMind."""

import argparse

from machinemind.config import DOCUMENTS_DIR

LICENSE = "Original work by the project author (synthetic); same license as the repository"
VERSION = "2026-12"

DOCS = [
("SYN-01", "syn01_tool_wear.md", "Tool Wear and Tool Life", "machining", """
# Tool Wear and Tool Life
## What tool wear is
Cutting tools lose material at the cutting edge through abrasion, adhesion and heat. This gradual loss is called tool wear. Tool wear is commonly tracked as accumulated time in cut, measured in minutes, and many sites define a tool-life limit for each tool type and material.
## Effects of increasing wear
As a tool wears, cutting forces and torque usually rise, surface finish tends to degrade, and more heat is generated at the cutting zone. A worn tool can also chip or break suddenly, especially under heavy load.
## What to look at
Rising torque at a constant setup, a growing tool-wear counter, noise changes and worsening surface finish are typical indicators. A qualified person can inspect the cutting edge for flank wear, chipping or built-up material once the machine has been made safe according to site procedure. Tool wear alone is not a failure; risk increases when high wear coincides with high load.
"""),

("SYN-02", "syn02_overheating.md", "Overheating and Heat Dissipation", "machining", """
# Overheating and Heat Dissipation
## Temperature difference and speed
Machines shed heat to the surrounding air and to coolant. Heat-dissipation problems tend to appear as unusual combinations of process temperature, air temperature and rotational speed. Low rotational speed reduces airflow and convective cooling on many machines, so an unusual temperature difference at low speed deserves a look at the cooling path. Interpretation depends on the machine; a small or large difference can also come from ambient changes or sensor drift.
## Possible causes
Restricted coolant flow, low coolant level, fouled filters or heat exchangers, slow or failed cooling fans, blocked ventilation openings, and high ambient temperature can all reduce heat removal.
## Inspection ideas
Qualified personnel can check coolant level and flow, filters, fan operation and ventilation paths following site procedures, and compare the readings with recent normal operation.
"""),

("SYN-03", "syn03_power.md", "Mechanical Power Anomalies", "machining", """
# Mechanical Power Anomalies
## Mechanical power
Mechanical power equals torque multiplied by angular speed. With torque in newton-metres and speed in revolutions per minute, power in watts is torque x rpm x 2 x pi / 60.
## Unusually low power
Unusually low power for the commanded operation can indicate underload, such as a tool not engaging the work or a broken tool, or a loss of drive transmission through slipping belts or couplings.
## Unusually high power
Unusually high power can indicate a heavy cut, a dull tool, binding, or extra friction from lubrication or bearing problems.
## Interpretation
Power must be compared with what is typical for the operation. A value that is normal for one job can be abnormal for another.
"""),

("SYN-04", "syn04_overstrain.md", "Overstrain and Overload", "machining", """
# Overstrain and Overload
## Overstrain
Overstrain occurs when mechanical loading exceeds what the tool, workpiece or machine can tolerate. High torque is a direct indicator, and the effect is stronger when the tool is already worn, because worn tools need more force to cut.
## Contributing factors
Aggressive feed or depth of cut, harder-than-expected material, poor workholding, worn tools and lubrication problems all contribute to overload.
## Investigation
Review the tool condition and wear counter, the programmed cutting parameters and the material batch. Do not bypass or raise load limits to keep running; escalate to qualified maintenance staff.
"""),

("SYN-05", "syn05_lubrication.md", "Lubrication Basics", "general", """
# Lubrication Basics
## Why lubrication matters
Lubricant reduces friction and carries heat away from moving contacts. Too little, degraded or contaminated lubricant increases friction, which can show up as higher torque and higher temperatures.
## Typical problems
Low level, wrong grade, contamination by dust, water or metal particles, old or oxidised lubricant, and blocked delivery lines are common problems. Over-lubrication can also raise temperatures and cause leaks.
## Checking
Follow the manufacturer's lubrication schedule and specified lubricant. Qualified personnel can check level and appearance (colour, cloudiness, particles) at defined points when the machine is safe to access.
"""),

("SYN-06", "syn06_bearings.md", "Bearing Condition", "general", """
# Bearing Condition
## Early signs
Increasing vibration, new or changing noise, rising bearing temperature, and gradually rising torque or friction are typical early signs of bearing degradation.
## Limits of the available data
Torque, speed and temperature readings alone cannot confirm a bearing fault. Vibration measurement, acoustic or oil analysis, and physical inspection by qualified personnel are the usual ways to investigate.
## Common causes
Inadequate lubrication, contamination, misalignment, overload, and normal fatigue near the end of service life.
"""),

("SYN-07", "syn07_rotational_speed.md", "Rotational Speed Deviations", "machining", """
# Rotational Speed Deviations
## Speed deviations
Rotational speed that falls below the setpoint under load can point to drive or motor problems, slipping belts, overload or power supply issues. Speed that is unstable or erratic may indicate control or sensor problems.
## Effects
Low speed reduces cooling airflow on many machines and changes cutting conditions, which can raise temperatures and tool wear. High speed raises power demand and heat generation.
## Investigation
Compare actual speed with the programmed setpoint and with normal values, check for load changes, and review drive alarms.
"""),

("SYN-08", "syn08_anomaly_triage.md", "Interpreting Anomaly Flags", "general", """
# Interpreting Anomaly Flags
## What an anomaly flag means
An anomaly flag says a reading is unusual compared with a reference set of data. It does not say that the machine is faulty. Unusual readings may come from a new product, a changed setup, or a sensor problem.
## First checks
Confirm the reading is plausible (units and range), check sensor calibration, wiring and drift, check whether operating conditions changed, and compare with other measurements taken at the same time.
## Escalation
If unusual readings persist, or several measurements deviate together, escalate to qualified maintenance personnel for inspection.
"""),

("SYN-09", "syn09_safety.md", "General Inspection Safety", "general", """
# General Inspection Safety
## General principles
Follow site safety procedures at all times. Before inspection or maintenance, machines should be stopped and energy sources isolated by authorised personnel using the site's lockout and tagout process.
## Hazards
Hot surfaces, rotating parts, stored energy, and exposure to coolant and lubricant are common hazards.
## Scope of this tool
Reports from this system are suggestions for qualified humans. They do not authorise or instruct repairs, and they do not verify the physical condition of any machine.
"""),

("SYN-10", "syn10_environment.md", "Ambient Conditions and Context", "general", """
# Ambient Conditions and Context
## Ambient effects
Ambient temperature changes with season, time of day and workshop ventilation. Process temperature readings shift with ambient temperature, so absolute temperatures can be misleading.
## Compare like with like
Compare readings with data from similar operating conditions, product and shift. A reading that is unusual overall may be normal for specific conditions.
## Contamination
Dust, mist and chips can foul filters, sensors and cooling surfaces and gradually reduce cooling performance.
"""),

("SYN-11", "syn11_limits_of_prediction.md", "Sudden Failures and Limits of Prediction", "general", """
# Sudden Failures and Limits of Prediction
## Sudden failures
Some failures occur with little or no warning in the available data, for example electrical faults, material defects, operator error or one-off events. Sensor-based models cannot anticipate these.
## Meaning of a risk score
A failure-risk score is an estimate based on past patterns, not a guarantee. Low scores do not rule out failure, and high scores do not mean a failure will occur. Both false alarms and missed failures happen.
## Use with judgement
Combine risk estimates with inspection results, maintenance history and operator experience.
"""),

("SYN-12", "syn12_records.md", "Maintenance Record Keeping", "general", """
# Maintenance Record Keeping
## What to record
Record the date and time, machine identifier, the readings that triggered the alert, inspection findings, actions taken and by whom, parts replaced, and the outcome.
## Why it matters
Good records allow trends to be tracked over time and help decide whether recurring alerts point to a real problem.
## Feedback
Recording whether an alert was a true problem or a false alarm helps improve thresholds and models later.
"""),

("SYN-13", "syn13_product_variants.md", "Product Variants and Load Tolerance", "machining", """
# Product Variants and Load Tolerance
## Quality variants
In this reference setting, products are made in variants labelled L, M and H. Variants can tolerate different loads, so the same torque and wear combination may be acceptable for one variant and excessive for another.
## Implication
Compare readings with baselines for the same variant. Do not apply a single load threshold to all variants.
## Note
These labels are product variants, not machine identifiers.
"""),

("SYN-14", "syn14_data_quality.md", "Sensor Data Quality Checks", "general", """
# Sensor Data Quality Checks
## Units
Temperatures in Kelvin and Celsius differ by about 273 degrees, so a file in the wrong unit will look wildly abnormal. Torque, speed and wear also have defined units; confirm them before analysis.
## Common data problems
Missing values, duplicated rows, values outside physically possible ranges, stuck sensors repeating the same value, unexpected text in numeric columns and inconsistent column names are common.
## Handling
Validate files before analysis. Reject or flag bad rows with a clear message, and never silently fill in values for safety-relevant analysis.
"""),
]


def render(doc_id, title, machine_type, body):
    return (
        f"---\ndoc_id: {doc_id}\ntitle: {title}\n"
        "source: Self-written synthetic document for the MachineMind project\n"
        f"license: {LICENSE}\nurl: n/a (synthetic document)\n"
        f"version: {VERSION}\nmachine_type: {machine_type}\n"
        "equipment_model: n/a\ndoc_type: synthetic\n---\n"
        f"{body.strip()}\n"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    DOCUMENTS_DIR.mkdir(exist_ok=True)

    for doc_id, fname, title, mt, body in DOCS:
        path = DOCUMENTS_DIR / fname

        if path.exists() and not args.force:
            print("exists, skipped:", fname)
            continue

        path.write_text(render(doc_id, title, mt, body), encoding="utf-8")
        print("wrote", fname)

    rows = "\n".join(
        f"| {d} | {f} | {t} | synthetic | n/a | {LICENSE} |"
        for d, f, t, _, _ in DOCS
    )

    (DOCUMENTS_DIR / "SOURCES.md").write_text(
        "# Document sources and licenses\n\n"
        "Every indexed document must appear here with its license and URL. "
        "Do not include a document whose terms are unclear.\n\n"
        "All SYN-* documents are synthetic, written for this project. They are "
        "general guidance, not manufacturer manuals, standards or real maintenance records.\n\n"
        "| doc_id | file | title | type | URL | license |\n"
        "|---|---|---|---|---|---|\n"
        f"{rows}\n",
        encoding="utf-8"
    )

    print("wrote SOURCES.md")


if __name__ == "__main__":
    main()
