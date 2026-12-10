"""The EDA catalog describes inputs and routes each chart to an analysis family."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Chart:
    id: str
    name: str
    category: str
    description: str
    family: str
    required: str
    optional: str
    options: str
    minimum_features: int = 0
    feature_type: str = "num"

    def public(self):
        record = asdict(self)
        for key in ("required", "optional"):
            record[key] = dict(item.split(":") for item in record[key].split())
        record["options"] = self.options.split()
        record["exports"] = ["png", "svg", "csv"]
        record["limits"] = "Some estimators and point displays use a deterministic sample. The chart states its scope."
        return record


CHARTS = {}


def register(category, family, rows, *, required="", optional="", options="", minimum=0, feature_type="num"):
    for identifier, name, description, *overrides in rows:
        req, opt, controls, min_features = [*overrides, *[required, optional, options, minimum][len(overrides) :]]
        if identifier in CHARTS:
            raise ValueError(f"Duplicate chart identifier: {identifier}")
        CHARTS[identifier] = Chart(
            identifier, name, category, description, family, req, opt, controls, min_features, feature_type
        )


register(
    "Univariate",
    "numeric",
    [
        ("histogram", "Histogram", "Compare counts in common numeric bins."),
        ("kde", "Kernel density", "Estimate the shape and modes of a continuous distribution."),
        ("density", "Density histogram", "Compare distributions on a common probability-density scale."),
        ("ecdf", "Empirical CDF", "Find the fraction of observations at or below each value."),
        ("cumulative_frequency", "Cumulative frequency", "Find the number of observations at or below each value."),
        ("frequency", "Frequency polygon", "Connect neighboring histogram bins to compare distribution shapes."),
        ("box", "Box plot", "Compare medians, quartiles and potential outliers."),
        ("violin", "Violin plot", "Compare distribution shape as well as central tendency."),
        ("raincloud", "Raincloud plot", "See density, a box summary and individual observations together."),
        ("strip", "Strip plot", "Compare individual observations by group with deterministic jitter."),
        ("swarm", "Swarm plot", "Separate nearby marks so concentrations are visible."),
        ("rug", "Rug plot", "Mark the exact positions of individual displayed observations."),
        ("qq", "Normal Q–Q plot", "Compare observed quantiles with theoretical normal quantiles."),
        ("normal", "Normal-fit comparison", "Compare the empirical distribution with a fitted normal density."),
        ("log_distribution", "Log distribution", "Examine the spread of positive values on a natural-log scale."),
        ("describe", "Descriptive statistics", "Compare center, variation, quantiles and distribution shape."),
    ],
    required="x:num",
    optional="color:cat",
    options="bins",
)

register(
    "Univariate",
    "category",
    [
        ("bar", "Bar chart", "Compare counts or numeric aggregates by category."),
        ("horizontal_bar", "Horizontal bar chart", "Compare long category labels on a horizontal scale."),
        ("count", "Count plot", "Show the observed frequency of each category."),
        ("percentage", "Category percentages", "Show category shares of all filtered rows."),
        ("pareto", "Pareto chart", "Find which ranked categories account for most observations."),
        ("pie", "Pie chart", "Show how a few categories divide the whole."),
        ("donut", "Donut chart", "Show proportions in a ring with room for labels."),
        ("treemap", "Treemap", "Compare category shares, with optional nested groups."),
        ("sunburst", "Sunburst", "Show category shares and subcategory composition."),
        ("waffle", "Waffle chart", "Show approximate shares as 100 tiles."),
    ],
    required="x:cat",
    optional="y:num color:cat",
    options="aggregation sort normalization",
)

register(
    "Bivariate",
    "category",
    [
        ("grouped_bar", "Grouped bar chart", "Compare values side by side across two categories."),
        ("stacked_bar", "Stacked bar chart", "Compare each category and its composition."),
        ("percent_stack", "100% stacked bar", "Compare within-category shares independently of total count."),
        ("contingency", "Contingency table", "Read exact counts for each combination of categories."),
        ("mosaic", "Mosaic plot", "Compare joint and conditional frequencies through rectangle areas."),
        ("category_heatmap", "Categorical association heatmap", "Compare observed joint category counts."),
    ],
    required="x:cat color:cat",
    optional="y:num",
    options="aggregation sort normalization",
)

register(
    "Bivariate",
    "numeric",
    [
        ("group_box", "Grouped box plot", "Compare numeric quartiles across categories."),
        ("group_violin", "Grouped violin plot", "Compare numeric distributions across categories."),
        ("group_histogram", "Grouped histogram", "Compare numeric bin counts across categories."),
        ("group_kde", "Grouped density", "Compare smoothed distributions across categories."),
        ("group_strip", "Grouped strip plot", "Inspect observations within each category."),
        ("group_mean", "Group means", "Compare the average of a numeric feature across categories."),
        ("group_median", "Group medians", "Compare the median of a numeric feature across categories."),
        ("group_error", "Group means and confidence intervals", "Compare means with t-based 95% confidence intervals."),
    ],
    required="x:num color:cat",
    options="bins",
)

register(
    "Bivariate",
    "relationship",
    [
        (
            "scatter",
            "Scatter plot",
            "Inspect relationships and individual source rows.",
            "x:num y:num",
            "color:cat symbol:cat size:num facet:cat",
            "trend",
            0,
        ),
        ("regression", "Scatter with regression line", "Inspect a least-squares trend in the filtered data."),
        (
            "bubble",
            "Bubble chart",
            "Represent a third numeric variable by bubble area.",
            "x:num y:num size:num",
            "color:cat symbol:cat facet:cat",
            "trend",
            0,
        ),
        ("hexbin", "Hexbin density", "Count observations in hexagonal cells."),
        ("density2d", "Two-dimensional density", "Count observations in two-dimensional bins."),
        ("contour", "Density contours", "Inspect contour levels of a smoothed two-dimensional count grid."),
        ("joint", "Joint plot", "Inspect paired observations and both marginal distributions."),
    ],
    required="x:num y:num",
    optional="color:cat symbol:cat size:num",
    options="bins trend",
)

register(
    "Multivariate",
    "multivariate",
    [
        (
            "scatter3d",
            "3D scatter",
            "Inspect three numeric variables in an interactive scene.",
            "x:num y:num z:num",
            "color:cat size:num",
            "",
            0,
        ),
        ("scatter_matrix", "Scatter matrix", "Compare all selected numeric feature pairs."),
        ("pair", "Pair plot", "Inspect the lower triangle of selected feature pairs."),
        ("bubble_matrix", "Bubble matrix", "Compare feature-pair correlations through symbol area."),
        ("parallel", "Parallel coordinates", "Compare multivariate numeric profiles row by row."),
        ("radar", "Group profile radar", "Compare standardized averages over selected features."),
        ("pca", "PCA projection", "Project standardized numeric features onto leading components."),
        (
            "feature_interaction",
            "Feature interaction",
            "Summarize mean response over bins of two numeric features.",
            "x:num y:num z:num",
            "",
            "bins",
            0,
        ),
        (
            "facets",
            "Faceted scatter",
            "View numeric relationships in separate category panels.",
            "x:num y:num color:cat",
            "",
            "trend",
            0,
        ),
        ("multivariate_density", "Projected density", "Inspect occupancy in the first two principal components."),
    ],
    optional="color:cat",
    options="bins",
    minimum=2,
)

register(
    "Multivariate",
    "multivariate",
    [
        ("parallel_categories", "Parallel categories", "Inspect common paths across selected categorical features."),
    ],
    minimum=2,
    feature_type="cat",
)

register(
    "Correlation",
    "association",
    [
        ("correlation", "Association heatmap", "Compare associations across the selected features."),
        (
            "clustered_correlation",
            "Clustered association heatmap",
            "Reorder features using average linkage on association strength.",
        ),
        ("correlation_matrix", "Numeric association matrix", "Read the selected pairwise association coefficients."),
        ("correlation_ranking", "Association ranking", "Rank feature pairs by association magnitude."),
        ("correlation_network", "Association network", "Display pairs at or above the selected magnitude threshold."),
        ("correlated_pairs", "Strongly associated pairs", "Read pairs meeting the association threshold."),
        ("vif", "Variance inflation factors", "Diagnose linear multicollinearity among selected numeric features."),
    ],
    options="method threshold",
    minimum=2,
)

register(
    "Missing Values",
    "quality",
    [
        ("missing", "Missing values by column", "Count missing cells by column."),
        ("missing_percentage", "Missing value percentages", "Compare the percentage of missing cells per column."),
        ("missing_matrix", "Missing values matrix", "Locate missing cells across displayed rows and features."),
        ("missing_heatmap", "Missing values heatmap", "Inspect displayed missingness at row–column intersections."),
        ("missing_correlation", "Missingness correlation", "Compare correlations of binary missingness indicators."),
        ("missing_by_row", "Missing values per row", "Inspect the distribution of missing field counts."),
        ("missing_patterns", "Missingness patterns", "Find commonly co-occurring missing columns."),
        (
            "missing_group",
            "Missingness by category",
            "Compare missing percentages across a category.",
            "x:any color:cat",
        ),
        (
            "missing_time",
            "Missingness over time",
            "Compare missing percentages across time buckets.",
            "x:any time:time",
            "",
            "frequency",
        ),
        (
            "duplicates",
            "Duplicate distribution",
            "Compare unique and repeated rows, marking later copies as duplicates.",
        ),
        ("dtype", "Data type distribution", "Count detected column types."),
        ("unique", "Unique value distribution", "Compare distinct nonmissing value counts by column."),
        ("quality_summary", "Data quality summary", "Review column types, cardinality and missing counts."),
    ],
)

register(
    "Outliers",
    "anomaly",
    [
        ("outlier_box", "Outlier box plot", "Inspect distribution and points flagged by the selected method."),
        ("outlier_scatter", "Outlier scatter", "Inspect flagged samples in two dimensions.", "x:num y:num"),
        (
            "outlier_distribution",
            "Outlier distribution",
            "Compare distributions of flagged and unflagged observations.",
        ),
        ("anomaly_score", "Anomaly score histogram", "Inspect the magnitude of outlier scores."),
        (
            "outlier_frequency",
            "Outlier frequency by feature",
            "Count flags from univariate detection for each selected feature.",
        ),
        ("outlier_percentage", "Outlier percentage by feature", "Compare univariate flag rates by feature."),
        (
            "anomaly_projection",
            "Multivariate anomaly projection",
            "Inspect multivariate flags in a two-component projection.",
            "",
            "",
            "method contamination threshold",
            2,
        ),
    ],
    required="x:num",
    optional="",
    options="method contamination threshold bins",
)

register(
    "Statistics",
    "hypothesis",
    [
        (
            "statistics",
            "Statistical summary",
            "Calculate descriptive statistics and a confidence interval for the mean.",
        ),
        (
            "hypothesis",
            "Hypothesis test",
            "Compare selected distributions or paired features with an appropriate test.",
        ),
        (
            "normality",
            "Normality tests",
            "Evaluate normality diagnostics and Holm-adjusted p-values across selected columns.",
        ),
    ],
    required="x:num",
    optional="y:num color:cat",
    options="method alpha",
)

register(
    "Target",
    "target",
    [
        ("target_distribution", "Target distribution", "Inspect numeric target distributions or class counts."),
        ("target_imbalance", "Class imbalance", "Compare class frequencies and shares."),
        ("target_feature", "Feature versus target", "Inspect how a feature varies with the target.", "x:num"),
        (
            "target_association",
            "Target association ranking",
            "Rank numeric or categorical features by association with the target.",
        ),
        ("target_mi", "Target mutual information", "Estimate univariate dependencies with the selected target."),
        ("target_missing", "Missing values by class", "Compare feature missingness across target classes."),
        ("target_outliers", "Outliers by class", "Compare feature-level IQR flag rates across classes.", "x:num"),
        (
            "target_skew",
            "Target skewness and transformation",
            "Compare the raw distribution with a signed log transform.",
        ),
        (
            "target_category",
            "Target distribution by category",
            "Compare numeric target quartiles across categories.",
            "color:cat",
        ),
        (
            "target_nonlinear",
            "Nonlinear feature–target profile",
            "Compare mean target over feature quantile bins.",
            "x:num",
        ),
        (
            "target_test",
            "Class-wise statistical comparison",
            "Compare a numeric feature across observed target classes.",
            "x:num",
        ),
    ],
    options="bins",
)

register(
    "Time Series",
    "time",
    [
        ("time_line", "Time-series line", "Inspect numeric values over observed or resampled timestamps."),
        ("time_area", "Time-series area", "Inspect magnitude and change over time."),
        ("rolling_mean", "Rolling mean", "Smooth a trailing window of observations."),
        ("rolling_median", "Rolling median", "Smooth a trailing window with robust medians."),
        ("rolling_std", "Rolling standard deviation", "Compare local variation over time."),
        ("rolling_variance", "Rolling variance", "Compare local squared variation over time."),
        (
            "seasonal",
            "Seasonal decomposition",
            "Separate an equally spaced series into additive trend, seasonality and residuals.",
        ),
        ("trend", "Trend analysis", "Compare the observed series with a linear trend."),
        ("seasonality", "Seasonality by month", "Compare observations by calendar month."),
        ("acf", "Autocorrelation function", "Compare correlations between an evenly spaced series and its lags."),
        ("pacf", "Partial autocorrelation function", "Estimate lag effects after controlling for intervening lags."),
        ("lag", "Lag plot", "Inspect the relationship between observations separated by the chosen lag."),
        ("lag_heatmap", "Lag correlation heatmap", "Compare relationships among successive lagged versions."),
        (
            "cross_correlation",
            "Cross-correlation",
            "Compare two equally spaced series at positive and negative lags.",
            "time:time y:num x:num",
        ),
        ("calendar", "Calendar heatmap", "Inspect daily aggregates organized by ISO week and day."),
        ("resampling", "Time-based aggregation", "Compare values aggregated by time bucket."),
        (
            "forecast",
            "Forecast versus actual",
            "Compare uploaded predictions and actual values by timestamp.",
            "time:time y:num x:num",
        ),
        (
            "prediction_interval",
            "Prediction interval",
            "Display uploaded lower and upper bounds around a forecast.",
            "time:time y:num lower:num upper:num",
            "x:num",
        ),
    ],
    required="time:time y:num",
    optional="color:cat",
    options="frequency period lag aggregation",
)

register(
    "Price & Finance",
    "finance",
    [
        ("price_line", "Price line chart", "Inspect observed asset prices or cloud rates over time."),
        ("price_area", "Price area chart", "Compare price or rate ranges over time."),
        ("price_step", "Step price chart", "Highlight discrete price and tariff changes."),
        (
            "candle",
            "Candlestick",
            "Read the supplied open, high, low and close for each period.",
            "time:time open:num high:num low:num close:num",
        ),
        (
            "ohlc",
            "OHLC chart",
            "Inspect open, high, low and close using financial bars.",
            "time:time open:num high:num low:num close:num",
        ),
        (
            "heikin_ashi",
            "Heikin-Ashi",
            "Compare smoothed candles calculated from valid OHLC data.",
            "time:time open:num high:num low:num close:num",
        ),
        ("high_low", "High–low range", "Inspect observed bounds through time.", "time:time high:num low:num"),
        (
            "price_volume",
            "Price and volume",
            "Compare price and reported volume in synchronized panels.",
            "time:time y:num volume:num",
        ),
        (
            "assets",
            "Multi-asset price comparison",
            "Compare assets or cloud providers on a shared value scale.",
            "time:time y:num color:cat",
        ),
        (
            "normalized",
            "Normalized price comparison",
            "Compare series rebased to 100 at their first positive observation.",
            "time:time y:num color:cat",
        ),
        ("sma", "Simple moving average", "Inspect the arithmetic mean over a trailing window."),
        ("ema", "Exponential moving average", "Inspect a moving average with exponentially declining weights."),
        ("wma", "Weighted moving average", "Inspect a trailing average with linearly increasing weights."),
        ("bollinger", "Bollinger Bands", "Compare a moving average with bands defined by rolling standard deviation."),
        (
            "vwap",
            "Cumulative VWAP",
            "Compare price with cumulative volume-weighted average price.",
            "time:time y:num volume:num",
        ),
        ("rsi", "Relative Strength Index", "Compare smoothed gains and losses on a scale from 0 to 100."),
        ("macd", "MACD", "Compare exponential moving averages with a signal line and histogram."),
        (
            "stochastic",
            "Stochastic oscillator",
            "Place the closing price within its recent high–low range.",
            "time:time high:num low:num close:num",
        ),
        (
            "atr",
            "Average True Range",
            "Measure price variation including changes across adjacent periods.",
            "time:time high:num low:num close:num",
        ),
        (
            "adx",
            "Average Directional Index",
            "Estimate trend strength from smoothed directional movement.",
            "time:time high:num low:num close:num",
        ),
        (
            "obv",
            "On-Balance Volume",
            "Accumulate signed volume according to successive price changes.",
            "time:time y:num volume:num",
        ),
        (
            "ichimoku",
            "Ichimoku cloud",
            "Compare rolling high–low midpoints and displaced leading spans.",
            "time:time high:num low:num close:num",
        ),
        ("returns", "Period returns", "Measure percentage change between consecutive observations."),
        ("log_returns", "Log returns", "Measure log price change between consecutive observations."),
        ("cumulative_returns", "Cumulative returns", "Compare compounded changes since the first observation."),
        ("rolling_returns", "Rolling returns", "Compare percentage changes over a trailing period."),
        ("rolling_volatility", "Rolling volatility", "Compare trailing standard deviation of period returns."),
        (
            "annualized_volatility",
            "Annualized volatility",
            "Scale return volatility using the supplied periods per year.",
        ),
        ("maximum_drawdown", "Maximum drawdown", "Compare worst peak-to-trough declines across series."),
        ("drawdown", "Drawdown area", "Inspect distance from each series' running peak."),
        (
            "return_distribution",
            "Return distribution",
            "Inspect the shape and concentration of realized period returns.",
        ),
        ("return_histogram", "Return histogram", "Compare counts of period returns in common bins."),
        (
            "risk_return",
            "Risk–return scatter",
            "Compare observed mean return and variability across groups.",
            "time:time y:num color:cat",
        ),
        (
            "asset_correlation",
            "Correlation between assets",
            "Compare correlations of returns observed on matching periods.",
            "time:time y:num color:cat",
        ),
        (
            "rolling_correlation",
            "Rolling return correlation",
            "Compare two series' return correlations on shared periods.",
            "time:time y:num x:num",
        ),
        ("return_heatmap", "Return heatmap", "Inspect period changes across assets or rate series."),
        ("monthly_performance", "Monthly performance heatmap", "Compound period changes by calendar year and month."),
        (
            "calendar_performance",
            "Calendar performance heatmap",
            "Inspect observed daily compounded changes in calendar order.",
        ),
        (
            "cloud_price_mix",
            "Cloud rates by provider and region",
            "Compare typical rates by provider and region within a comparable SKU and unit.",
            "x:cat color:cat y:num",
            "",
            "aggregation sort normalization",
        ),
    ],
    required="time:time y:num",
    optional="color:cat",
    options="frequency period annual_periods deviation bins",
)
