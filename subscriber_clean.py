import pandas as pd
df = pd.read_csv("data/raw/subscribers.csv") 
print(df.shape)
print(df.dtypes)
print(df.isnull().sum())
print((df.isnull().mean() * 100).round(2))


#Audit: subscribers
print("subscribers —", 
    f"{df.shape[0]} rows, "
    f"{df.duplicated().sum()} exact duplicate rows, "
    f"{df['subscriber_id'].nunique()} distinct subscriber_id, "
    f"{df['age'].isna().sum()} blank age, "
    f"{((df['age']<10) |(df['age']>100)).sum()} age values outside 10-100, "
    f"{df['payment_mode'].isna().sum()} blank payment_mode, "
    f"{df['city'].nunique()} distinct raw city spellings, "
    f"{df['auto_renew'].nunique()} distinct raw auto_renew spellings, "
    f"{df['next_cycle_recharge_inr'].isna().sum()} blank next_cycle_recharge_inr")


#Cleaning: subscribers
#Remove exact duplicate rows
df=df.drop_duplicates()

# city: remove spaces, ignore cases
city = df["city"].str.strip().str.lower()
city_before = df["city"].copy()
print("city values changed:", (city_before != df["city"]).sum())       
df["city"] = city.replace({
    "chennai": "Chennai",     "madras": "Chennai",
    "mumbai": "Mumbai",       "bombay": "Mumbai",
    "bengaluru": "Bengaluru", "bangalore": "Bengaluru",
    "delhi": "Delhi",         "new delhi": "Delhi",
    "hyderabad": "Hyderabad", "hyd": "Hyderabad",
    "pune": "Pune","kolkata": "Kolkata", "calcutta": "Kolkata",
})

df["auto_renew"] = df["auto_renew"].str.lower().replace({ "y": "Yes", "yes": "Yes", "n": "No", "no": "No"})

wrong_age = (df["age"]<10)|(df["age"] >100)
df.loc[wrong_age, "age"] = None
cities = df["city"].value_counts()
print(",".join(f"{name} {count}" for name, count in cities.items()))

renew = df["auto_renew"].value_counts()
auto_before = df["auto_renew"].copy()
print("auto_renew values changed:", (auto_before != df["auto_renew"]).sum())  # expect 695
print("auto_renew No", renew["No"], "/ Yes", renew["Yes"])

print(df["age"].isna().sum(), "missing age and", df["payment_mode"].isna().sum(), "missing payment_mode remain")

churned = df["churned"].sum()
percent = round(df["churned"].mean() * 100, 2)
print(churned, "churned subscribers (" + str(percent) + "%)")
df.to_csv("data/clean/subscribers.csv", index=False)


