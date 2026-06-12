class helpers:
    def inspect_df(self, df, title):
        print(f"<><><><><> {title} <><><><><>")
        print("\n=== Head ===")
        print(df.head(10))
        print("\n=== Na sum ===")
        print(f"\n{df.isna().sum()}")
        print("\n=== Data types ===")
        print(df.dtypes)

