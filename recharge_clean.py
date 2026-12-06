import pandas as pd
df = pd.read_csv("data/raw/subscribers.csv")
df2=pd.read_csv("data/raw/recharges.csv")
print(df2.shape)
print(df2.dtypes)  
print(df2.isnull().sum())
print((df2.isna().mean() * 100).round(2))

#Audit: recharges
print("recharges —",
    f"{df2.shape[0]} rows, "
    f"{df2.duplicated().sum()} exact duplicate rows, "
    f"{df2['recharge_id'].nunique()} distinct recharge_id, "
    f"{pd.to_numeric(df2['amount_inr'], errors='coerce').isna().sum()} amount_inr values that are not plain numbers, "
    f"{df2['status'].nunique()} distinct raw status spellings, "
    f"{df2[~df2['subscriber_id'].isin(df['subscriber_id'])].shape[0]} rows whose subscriber_id does not exist in subscribers.csv")


#Cleaning :recharges



df = pd.read_csv("data/clean/subscribers.csv")
df2 = pd.read_csv("data/raw/recharges.csv")

df2 = df2.drop_duplicates()
df2 = df2[df2["subscriber_id"].isin(df["subscriber_id"])]
df2["status"] = df2["status"].str.lower()

df2["amount_inr"] = pd.to_numeric(df2["amount_inr"], errors="coerce")
rebuilt = df2["amount_inr"].isna().sum()

df2 = df2.merge(df[["subscriber_id", "monthly_recharge_inr"]], on="subscriber_id", how="left")
df2["amount_inr"] = df2["amount_inr"].fillna(df2["monthly_recharge_inr"])
df2["amount_inr"] = df2["amount_inr"].astype(int)
df2 = df2.drop(columns=["monthly_recharge_inr"])
df2["recharge_date"] = pd.to_datetime(df2["recharge_date"])

counts = df2["status"].value_counts()
total = df2[df2["status"] == "success"]["amount_inr"].sum()
print(f"{rebuilt:,} amounts rebuilt; status success {counts['success']:,}, failed {counts['failed']:,}, pending {counts['pending']:,}; total successful recharge amount INR {total:,}")
df2.to_csv("data/clean/recharges.csv", index=False)