#loading datasets
import pandas as pd

df = pd.read_csv("datasets/US_Accidents_March23.csv")

#dropping irrelevant features
df.drop([
    'End_Time',
    'Start_Lat', 'Start_Lng',
    'Street', 'City', 'County',
    'State', 'Country'
], axis=1, inplace=True)

#relevant attributes
df = df[[
    'Severity',
    'Start_Time',
    'Distance(mi)',
    'Temperature(F)',
    'Humidity(%)',
    'Visibility(mi)',
    'Wind_Speed(mph)',
    'Precipitation(in)',
    'Weather_Condition',
    'Traffic_Signal'
]]
#handling missing values
num_cols = [
    'Distance(mi)', 'Temperature(F)', 'Humidity(%)',
    'Visibility(mi)', 'Wind_Speed(mph)', 'Precipitation(in)'
]

for col in num_cols:
    df[col].fillna(df[col].median(), inplace=True)

df['Weather_Condition'].fillna(
    df['Weather_Condition'].mode()[0],
    inplace=True
)

df['Traffic_Signal'] = df['Traffic_Signal'].fillna(False)
df['Traffic_Signal'] = df['Traffic_Signal'].astype(int)

#cleaning start time
df['Start_Time'] = pd.to_datetime(df['Start_Time'], errors='coerce')
df.dropna(subset=['Start_Time'], inplace=True)

#extracting time based features
df['Hour'] = df['Start_Time'].dt.hour

#DayType (0 = Weekday, 1 = Weekend)
df['DayType'] = df['Start_Time'].dt.dayofweek.apply(
    lambda x: 1 if x >= 5 else 0
)

df.drop(['Start_Time'], axis=1, inplace=True)

#create road condition
df['Road_Condition'] = df['Precipitation(in)'].apply(
    lambda x: 1 if x > 0 else 0
)

#cleaning weather conditions
def simplify_weather(w):
    w = str(w).lower()
    if 'rain' in w or 'storm' in w:
        return 'Rainy'
    elif 'fog' in w or 'mist' in w:
        return 'Foggy'
    elif 'snow' in w:
        return 'Snowy'
    else:
        return 'Clear'

df['Weather_Condition'] = df['Weather_Condition'].apply(simplify_weather)

#converting severity
def risk_level(sev):
    if sev <= 2:
        return 0   # Low
    elif sev == 3:
        return 1   # Medium
    else:
        return 2   # High

df['Risk'] = df['Severity'].apply(risk_level)
df.drop(['Severity'], axis=1, inplace=True)

#final dataset
print(df.head())
print(df.isnull().sum())
print(df.shape)

# Save cleaned dataset
df.to_csv("datasets/US_Accidents_Mar_cleaned.csv", index=False)
print("Cleaned dataset saved successfully!")

