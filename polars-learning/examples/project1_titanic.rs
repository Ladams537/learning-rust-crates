use polars::prelude::*;

fn read_csv() -> Result<DataFrame, PolarsError> {
    let file_path = PlPath::new("titanic/train.csv");
    let df = LazyCsvReader::new(file_path)
        .finish()?
        .collect()?;

    Ok(df)
}

// Takes ownership of `df` and returns a new one.
// `fill_null` consumes the DataFrame, so this is efficient.
fn fill_missing_values(df: DataFrame) -> Result<DataFrame, PolarsError> {
    df.fill_null(FillNullStrategy::Zero)
}

fn add_child_column(df: DataFrame) -> Result<DataFrame, PolarsError> {
    let is_child_expr = col("Age").lt_eq(lit(18.0)).alias("isChild");
    
    // Difference between Dataframe.with_column and LazyFrame.with_column
    df.lazy()
    .with_column(is_child_expr)
    .collect()
}

// Takes a reference `&df` and returns a new DataFrame with the analysis.
fn survival_by_group(df: &DataFrame) -> Result<DataFrame, PolarsError> {
    df.clone() // Clone so we don't consume the original
        .lazy() // Switch to Lazy API
        .group_by([col("Pclass"), col("Sex")]) // Group by Pclass and Sex
        .agg([
            col("Survived").mean().alias("survival_rate"),
            col("PassengerId").count().alias("group_size")
        ])
        .sort(["Pclass"], Default::default())
        .collect()
}

fn oldest_passengers(df: &DataFrame) -> Result<DataFrame, PolarsError> {
    df.clone()
        .lazy()
        .filter(col("Age").is_not_null())
        .sort(
            vec!["Age"],
            SortMultipleOptions {
                descending: vec![true],
                ..Default::default()
            },
        )
        .limit(10)
        .select([col("Name"), col("Age")])
        .collect()
}

fn main() {
    // We must use `let mut` because we will be re-assigning it.
    let mut titanic_data = read_csv().unwrap_or_else(|e| {
        eprintln!("Failed to read CSV: {}", e);
        std::process::exit(1);
    });

    // --- Task 1 & 2: Chaining transformations ---
    // Re-assign `titanic_data` with the new, transformed DataFrame.
    // We can chain these calls together.
    titanic_data = fill_missing_values(titanic_data).unwrap_or_else(|e| {
        eprintln!("Failed to fill missing values: {}", e);
        std::process::exit(1);
    });

    titanic_data = add_child_column(titanic_data).unwrap_or_else(|e| {
        eprintln!("Failed to add child column: {}", e);
        std::process::exit(1);
    });

    println!("--- Transformed Data (with isChild and filled Age) ---");
    println!(
        "{:?}",
        titanic_data
            .head(Some(5))
            .select(["Name", "Age", "isChild"])
            .unwrap_or_else(|e| {
                eprintln!("Failed to select columns: {}", e);
                std::process::exit(1);
            })
    );

    println!("\n--- Survival Rate by Pclass and Sex ---");
    let survival_stats = survival_by_group(&titanic_data).unwrap_or_else(|e| {
        eprintln!("Failed to get survival stats: {}", e);
        std::process::exit(1);
    });
    println!("{:?}", survival_stats);

    println!("\n--- Ten Oldest Passengers ---");
    let oldest = oldest_passengers(&titanic_data).unwrap_or_else(|e| {
        eprintln!("Failed to get oldest passengers: {}", e);
        std::process::exit(1);
    });
    println!("{:?}", oldest);
}