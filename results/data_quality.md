# Data Quality Report
- Shape: (500000, 22)
- Columns: Machine_ID, Machine_Type, Installation_Year, Operational_Hours, Temperature_C, Vibration_mms, Sound_dB, Oil_Level_pct, Coolant_Level_pct, Power_Consumption_kW, Last_Maintenance_Days_Ago, Maintenance_History_Count, Failure_History_Count, AI_Supervision, Error_Codes_Last_30_Days, Remaining_Useful_Life_days, Failure_Within_7_Days, Laser_Intensity, Hydraulic_Pressure_bar, Coolant_Flow_L_min, Heat_Index, AI_Override_Events

## Missing Values
- Laser_Intensity: 484844
- Hydraulic_Pressure_bar: 469660
- Coolant_Flow_L_min: 454376
- Heat_Index: 454786

## Duplicate Rows
- Count: 0

## Range Issues
- Temperature_C: 0 out-of-range rows
- Vibration_mms: 11467 out-of-range rows
- Sound_dB: 0 out-of-range rows
- Oil_Level_pct: 0 out-of-range rows
- Coolant_Level_pct: 0 out-of-range rows
- Power_Consumption_kW: 15175 out-of-range rows
- Operational_Hours: 0 out-of-range rows
