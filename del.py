import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind

plt.style.use("ggplot")
df = pd.read_csv("last_mile_delivery_dataset.csv")

print("Shape of Dataset :", df.shape)

df.head()
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())

print("\nDuplicate Rows :", df.duplicated().sum())
# Remove duplicate rows
df = df.drop_duplicates()

# Convert date and time columns
df["order_time"] = pd.to_datetime(df["order_time"])
df["delay_mins"] = pd.to_numeric(df["delay_mins"], errors="coerce")

df = df.dropna()

print("Cleaned Shape :", df.shape)
hour = df["order_time"].dt.hour

df["Period"] = np.where(
    ((hour>=8)&(hour<10)) |
    ((hour>=17)&(hour<20)),
    "Peak",
    "Off-Peak"
)
delay_summary = df.groupby("Period")["delay_mins"].agg(
    ["count","mean","median"]
)

print(delay_summary)
peak = df[df["Period"]=="Peak"]["delay_mins"]

off_peak = df[df["Period"]=="Off-Peak"]["delay_mins"]

t,p = ttest_ind(peak,off_peak)

print("T Statistic :",t)
print("P Value :",p)
delay_summary["mean"].plot(
    kind="bar",
    figsize=(6,4),
    title="Average Delay During Peak vs Off Peak"
)

plt.ylabel("Delay (minutes)")
plt.show()
difference = peak.mean()-off_peak.mean()

print("Average Difference :",round(difference,2),"minutes")
weather_delay = df.groupby("weather_condition")["delay_mins"].median()

print(weather_delay)
weather_delay.plot(
    kind="bar",
    figsize=(7,4),
    title="Median Delay by Weather"
)

plt.ylabel("Median Delay")
plt.show()
rain = df[df["weather_condition"]=="Rain"]

rain_order = rain.groupby("order_type")["delay_mins"].median()

print(rain_order.sort_values(ascending=False))
rain_order.sort_values().plot(
    kind="barh",
    figsize=(8,4),
    title="Order Type Affected by Rain"
)

plt.xlabel("Median Delay")
plt.show()
less2 = df[df["rider_experience_yrs"]<2]["delay_mins"]

more4 = df[df["rider_experience_yrs"]>4]["delay_mins"]
t,p = ttest_ind(less2,more4)

print("T Statistic :",t)

print("P Value :",p)
comparison = pd.DataFrame({

"Group":[
"Less than 2 Years",
"More than 4 Years"
],

"Average Delay":[
less2.mean(),
more4.mean()
]

})

print(comparison)
comparison.plot(
    x="Group",
    y="Average Delay",
    kind="bar",
    figsize=(6,4),
    legend=False,
    title="Rider Experience vs Delay"
)

plt.ylabel("Delay (minutes)")
plt.show()
df["On_Time"] = np.where(df["delay_mins"]<=10,1,0)

city_rate = df.groupby("city")["On_Time"].mean()*100
df["Month"] = df["order_time"].dt.month_name()

monthly = df.groupby("Month")["delay_mins"].mean()

months = [

"January",
"February",
"March",
"April",
"May",
"June",
"July",
"August",
"September",
"October",
"November",
"December"

]

monthly = monthly.reindex(months)
vehicle = df.groupby("vehicle_type")["delay_mins"].mean()
fig,ax = plt.subplots(1,3,figsize=(18,5))

city_rate.sort_values().plot(
    kind="bar",
    ax=ax[0],
    title="City On-Time Rate"
)

ax[0].set_ylabel("On-Time %")

monthly.plot(
    marker="o",
    ax=ax[1],
    title="Monthly Delay Trend"
)

ax[1].set_ylabel("Delay (minutes)")

vehicle.sort_values().plot(
    kind="bar",
    ax=ax[2],
    title="Vehicle Comparison"
)

ax[2].set_ylabel("Average Delay")

plt.tight_layout()

plt.show()
print("="*60)

print("BUSINESS INSIGHTS")

print("="*60)


