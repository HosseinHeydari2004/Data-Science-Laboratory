# Visualization catalog

The dataset registry contains 156 charts. The [EDA Studio guide](EDA_STUDIO.md) describes workflows, exports and computation limits. The application serves the catalog at `GET /api/v1/eda/catalog`.

Field types are num (numeric), cat (category or boolean), time (timestamp), and any. The feature count is in addition to named roles when specified. Target charts also require a workspace target.

## Univariate

| Chart and ID | Purpose | Required inputs | Optional inputs | Settings |
| --- | --- | --- | --- | --- |
| Histogram · `histogram` | Compare counts in common numeric bins. | `x:num` | `color:cat` | `bins` |
| Kernel density · `kde` | Estimate the shape and modes of a continuous distribution. | `x:num` | `color:cat` | `bins` |
| Density histogram · `density` | Compare distributions on a common probability-density scale. | `x:num` | `color:cat` | `bins` |
| Empirical CDF · `ecdf` | Find the fraction of observations at or below each value. | `x:num` | `color:cat` | `bins` |
| Cumulative frequency · `cumulative_frequency` | Find the number of observations at or below each value. | `x:num` | `color:cat` | `bins` |
| Frequency polygon · `frequency` | Connect neighboring histogram bins to compare distribution shapes. | `x:num` | `color:cat` | `bins` |
| Box plot · `box` | Compare medians, quartiles and potential outliers. | `x:num` | `color:cat` | `bins` |
| Violin plot · `violin` | Compare distribution shape as well as central tendency. | `x:num` | `color:cat` | `bins` |
| Raincloud plot · `raincloud` | See density, a box summary and individual observations together. | `x:num` | `color:cat` | `bins` |
| Strip plot · `strip` | Compare individual observations by group with deterministic jitter. | `x:num` | `color:cat` | `bins` |
| Swarm plot · `swarm` | Separate nearby marks so concentrations are visible. | `x:num` | `color:cat` | `bins` |
| Rug plot · `rug` | Mark the exact positions of individual displayed observations. | `x:num` | `color:cat` | `bins` |
| Normal Q–Q plot · `qq` | Compare observed quantiles with theoretical normal quantiles. | `x:num` | `color:cat` | `bins` |
| Normal-fit comparison · `normal` | Compare the empirical distribution with a fitted normal density. | `x:num` | `color:cat` | `bins` |
| Log distribution · `log_distribution` | Examine the spread of positive values on a natural-log scale. | `x:num` | `color:cat` | `bins` |
| Descriptive statistics · `describe` | Compare center, variation, quantiles and distribution shape. | `x:num` | `color:cat` | `bins` |
| Bar chart · `bar` | Compare counts or numeric aggregates by category. | `x:cat` | `y:num`, `color:cat` | `aggregation`, `sort`, `normalization` |
| Horizontal bar chart · `horizontal_bar` | Compare long category labels on a horizontal scale. | `x:cat` | `y:num`, `color:cat` | `aggregation`, `sort`, `normalization` |
| Count plot · `count` | Show the observed frequency of each category. | `x:cat` | `y:num`, `color:cat` | `aggregation`, `sort`, `normalization` |
| Category percentages · `percentage` | Show category shares of all filtered rows. | `x:cat` | `y:num`, `color:cat` | `aggregation`, `sort`, `normalization` |
| Pareto chart · `pareto` | Find which ranked categories account for most observations. | `x:cat` | `y:num`, `color:cat` | `aggregation`, `sort`, `normalization` |
| Pie chart · `pie` | Show how a few categories divide the whole. | `x:cat` | `y:num`, `color:cat` | `aggregation`, `sort`, `normalization` |
| Donut chart · `donut` | Show proportions in a ring with room for labels. | `x:cat` | `y:num`, `color:cat` | `aggregation`, `sort`, `normalization` |
| Treemap · `treemap` | Compare category shares, with optional nested groups. | `x:cat` | `y:num`, `color:cat` | `aggregation`, `sort`, `normalization` |
| Sunburst · `sunburst` | Show category shares and subcategory composition. | `x:cat` | `y:num`, `color:cat` | `aggregation`, `sort`, `normalization` |
| Waffle chart · `waffle` | Show approximate shares as 100 tiles. | `x:cat` | `y:num`, `color:cat` | `aggregation`, `sort`, `normalization` |

## Bivariate

| Chart and ID | Purpose | Required inputs | Optional inputs | Settings |
| --- | --- | --- | --- | --- |
| Grouped bar chart · `grouped_bar` | Compare values side by side across two categories. | `x:cat`, `color:cat` | `y:num` | `aggregation`, `sort`, `normalization` |
| Stacked bar chart · `stacked_bar` | Compare each category and its composition. | `x:cat`, `color:cat` | `y:num` | `aggregation`, `sort`, `normalization` |
| 100% stacked bar · `percent_stack` | Compare within-category shares independently of total count. | `x:cat`, `color:cat` | `y:num` | `aggregation`, `sort`, `normalization` |
| Contingency table · `contingency` | Read exact counts for each combination of categories. | `x:cat`, `color:cat` | `y:num` | `aggregation`, `sort`, `normalization` |
| Mosaic plot · `mosaic` | Compare joint and conditional frequencies through rectangle areas. | `x:cat`, `color:cat` | `y:num` | `aggregation`, `sort`, `normalization` |
| Categorical association heatmap · `category_heatmap` | Compare observed joint category counts. | `x:cat`, `color:cat` | `y:num` | `aggregation`, `sort`, `normalization` |
| Grouped box plot · `group_box` | Compare numeric quartiles across categories. | `x:num`, `color:cat` | — | `bins` |
| Grouped violin plot · `group_violin` | Compare numeric distributions across categories. | `x:num`, `color:cat` | — | `bins` |
| Grouped histogram · `group_histogram` | Compare numeric bin counts across categories. | `x:num`, `color:cat` | — | `bins` |
| Grouped density · `group_kde` | Compare smoothed distributions across categories. | `x:num`, `color:cat` | — | `bins` |
| Grouped strip plot · `group_strip` | Inspect observations within each category. | `x:num`, `color:cat` | — | `bins` |
| Group means · `group_mean` | Compare the average of a numeric feature across categories. | `x:num`, `color:cat` | — | `bins` |
| Group medians · `group_median` | Compare the median of a numeric feature across categories. | `x:num`, `color:cat` | — | `bins` |
| Group means and confidence intervals · `group_error` | Compare means with t-based 95% confidence intervals. | `x:num`, `color:cat` | — | `bins` |
| Scatter plot · `scatter` | Inspect relationships and individual source rows. | `x:num`, `y:num` | `color:cat`, `symbol:cat`, `size:num`, `facet:cat` | `trend` |
| Scatter with regression line · `regression` | Inspect a least-squares trend in the filtered data. | `x:num`, `y:num` | `color:cat`, `symbol:cat`, `size:num` | `bins`, `trend` |
| Bubble chart · `bubble` | Represent a third numeric variable by bubble area. | `x:num`, `y:num`, `size:num` | `color:cat`, `symbol:cat`, `facet:cat` | `trend` |
| Hexbin density · `hexbin` | Count observations in hexagonal cells. | `x:num`, `y:num` | `color:cat`, `symbol:cat`, `size:num` | `bins`, `trend` |
| Two-dimensional density · `density2d` | Count observations in two-dimensional bins. | `x:num`, `y:num` | `color:cat`, `symbol:cat`, `size:num` | `bins`, `trend` |
| Density contours · `contour` | Inspect contour levels of a smoothed two-dimensional count grid. | `x:num`, `y:num` | `color:cat`, `symbol:cat`, `size:num` | `bins`, `trend` |
| Joint plot · `joint` | Inspect paired observations and both marginal distributions. | `x:num`, `y:num` | `color:cat`, `symbol:cat`, `size:num` | `bins`, `trend` |

## Multivariate

| Chart and ID | Purpose | Required inputs | Optional inputs | Settings |
| --- | --- | --- | --- | --- |
| 3D scatter · `scatter3d` | Inspect three numeric variables in an interactive scene. | `x:num`, `y:num`, `z:num` | `color:cat`, `size:num` | — |
| Scatter matrix · `scatter_matrix` | Compare all selected numeric feature pairs. | 2+ `num` features | `color:cat` | `bins` |
| Pair plot · `pair` | Inspect the lower triangle of selected feature pairs. | 2+ `num` features | `color:cat` | `bins` |
| Bubble matrix · `bubble_matrix` | Compare feature-pair correlations through symbol area. | 2+ `num` features | `color:cat` | `bins` |
| Parallel coordinates · `parallel` | Compare multivariate numeric profiles row by row. | 2+ `num` features | `color:cat` | `bins` |
| Group profile radar · `radar` | Compare standardized averages over selected features. | 2+ `num` features | `color:cat` | `bins` |
| PCA projection · `pca` | Project standardized numeric features onto leading components. | 2+ `num` features | `color:cat` | `bins` |
| Feature interaction · `feature_interaction` | Summarize mean response over bins of two numeric features. | `x:num`, `y:num`, `z:num` | — | `bins` |
| Faceted scatter · `facets` | View numeric relationships in separate category panels. | `x:num`, `y:num`, `color:cat` | — | `trend` |
| Projected density · `multivariate_density` | Inspect occupancy in the first two principal components. | 2+ `num` features | `color:cat` | `bins` |
| Parallel categories · `parallel_categories` | Inspect common paths across selected categorical features. | 2+ `cat` features | — | — |

## Correlation

| Chart and ID | Purpose | Required inputs | Optional inputs | Settings |
| --- | --- | --- | --- | --- |
| Association heatmap · `correlation` | Compare associations across the selected features. | 2+ `num` features | — | `method`, `threshold` |
| Clustered association heatmap · `clustered_correlation` | Reorder features using average linkage on association strength. | 2+ `num` features | — | `method`, `threshold` |
| Numeric association matrix · `correlation_matrix` | Read the selected pairwise association coefficients. | 2+ `num` features | — | `method`, `threshold` |
| Association ranking · `correlation_ranking` | Rank feature pairs by association magnitude. | 2+ `num` features | — | `method`, `threshold` |
| Association network · `correlation_network` | Display pairs at or above the selected magnitude threshold. | 2+ `num` features | — | `method`, `threshold` |
| Strongly associated pairs · `correlated_pairs` | Read pairs meeting the association threshold. | 2+ `num` features | — | `method`, `threshold` |
| Variance inflation factors · `vif` | Diagnose linear multicollinearity among selected numeric features. | 2+ `num` features | — | `method`, `threshold` |

## Missing Values

| Chart and ID | Purpose | Required inputs | Optional inputs | Settings |
| --- | --- | --- | --- | --- |
| Missing values by column · `missing` | Count missing cells by column. | — | — | — |
| Missing value percentages · `missing_percentage` | Compare the percentage of missing cells per column. | — | — | — |
| Missing values matrix · `missing_matrix` | Locate missing cells across displayed rows and features. | — | — | — |
| Missing values heatmap · `missing_heatmap` | Inspect displayed missingness at row–column intersections. | — | — | — |
| Missingness correlation · `missing_correlation` | Compare correlations of binary missingness indicators. | — | — | — |
| Missing values per row · `missing_by_row` | Inspect the distribution of missing field counts. | — | — | — |
| Missingness patterns · `missing_patterns` | Find commonly co-occurring missing columns. | — | — | — |
| Missingness by category · `missing_group` | Compare missing percentages across a category. | `x:any`, `color:cat` | — | — |
| Missingness over time · `missing_time` | Compare missing percentages across time buckets. | `x:any`, `time:time` | — | `frequency` |
| Duplicate distribution · `duplicates` | Compare unique and repeated rows, marking later copies as duplicates. | — | — | — |
| Data type distribution · `dtype` | Count detected column types. | — | — | — |
| Unique value distribution · `unique` | Compare distinct nonmissing value counts by column. | — | — | — |
| Data quality summary · `quality_summary` | Review column types, cardinality and missing counts. | — | — | — |

## Outliers

| Chart and ID | Purpose | Required inputs | Optional inputs | Settings |
| --- | --- | --- | --- | --- |
| Outlier box plot · `outlier_box` | Inspect distribution and points flagged by the selected method. | `x:num` | — | `method`, `contamination`, `threshold`, `bins` |
| Outlier scatter · `outlier_scatter` | Inspect flagged samples in two dimensions. | `x:num`, `y:num` | — | `method`, `contamination`, `threshold`, `bins` |
| Outlier distribution · `outlier_distribution` | Compare distributions of flagged and unflagged observations. | `x:num` | — | `method`, `contamination`, `threshold`, `bins` |
| Anomaly score histogram · `anomaly_score` | Inspect the magnitude of outlier scores. | `x:num` | — | `method`, `contamination`, `threshold`, `bins` |
| Outlier frequency by feature · `outlier_frequency` | Count flags from univariate detection for each selected feature. | `x:num` | — | `method`, `contamination`, `threshold`, `bins` |
| Outlier percentage by feature · `outlier_percentage` | Compare univariate flag rates by feature. | `x:num` | — | `method`, `contamination`, `threshold`, `bins` |
| Multivariate anomaly projection · `anomaly_projection` | Inspect multivariate flags in a two-component projection. | 2+ `num` features | — | `method`, `contamination`, `threshold` |

## Statistics

| Chart and ID | Purpose | Required inputs | Optional inputs | Settings |
| --- | --- | --- | --- | --- |
| Statistical summary · `statistics` | Calculate descriptive statistics and a confidence interval for the mean. | `x:num` | `y:num`, `color:cat` | `method`, `alpha` |
| Hypothesis test · `hypothesis` | Compare selected distributions or paired features with an appropriate test. | `x:num` | `y:num`, `color:cat` | `method`, `alpha` |
| Normality tests · `normality` | Evaluate normality diagnostics and Holm-adjusted p-values across selected columns. | `x:num` | `y:num`, `color:cat` | `method`, `alpha` |

## Target

| Chart and ID | Purpose | Required inputs | Optional inputs | Settings |
| --- | --- | --- | --- | --- |
| Target distribution · `target_distribution` | Inspect numeric target distributions or class counts. | — | — | `bins` |
| Class imbalance · `target_imbalance` | Compare class frequencies and shares. | — | — | `bins` |
| Feature versus target · `target_feature` | Inspect how a feature varies with the target. | `x:num` | — | `bins` |
| Target association ranking · `target_association` | Rank numeric or categorical features by association with the target. | — | — | `bins` |
| Target mutual information · `target_mi` | Estimate univariate dependencies with the selected target. | — | — | `bins` |
| Missing values by class · `target_missing` | Compare feature missingness across target classes. | — | — | `bins` |
| Outliers by class · `target_outliers` | Compare feature-level IQR flag rates across classes. | `x:num` | — | `bins` |
| Target skewness and transformation · `target_skew` | Compare the raw distribution with a signed log transform. | — | — | `bins` |
| Target distribution by category · `target_category` | Compare numeric target quartiles across categories. | `color:cat` | — | `bins` |
| Nonlinear feature–target profile · `target_nonlinear` | Compare mean target over feature quantile bins. | `x:num` | — | `bins` |
| Class-wise statistical comparison · `target_test` | Compare a numeric feature across observed target classes. | `x:num` | — | `bins` |

## Time Series

| Chart and ID | Purpose | Required inputs | Optional inputs | Settings |
| --- | --- | --- | --- | --- |
| Time-series line · `time_line` | Inspect numeric values over observed or resampled timestamps. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `lag`, `aggregation` |
| Time-series area · `time_area` | Inspect magnitude and change over time. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `lag`, `aggregation` |
| Rolling mean · `rolling_mean` | Smooth a trailing window of observations. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `lag`, `aggregation` |
| Rolling median · `rolling_median` | Smooth a trailing window with robust medians. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `lag`, `aggregation` |
| Rolling standard deviation · `rolling_std` | Compare local variation over time. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `lag`, `aggregation` |
| Rolling variance · `rolling_variance` | Compare local squared variation over time. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `lag`, `aggregation` |
| Seasonal decomposition · `seasonal` | Separate an equally spaced series into additive trend, seasonality and residuals. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `lag`, `aggregation` |
| Trend analysis · `trend` | Compare the observed series with a linear trend. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `lag`, `aggregation` |
| Seasonality by month · `seasonality` | Compare observations by calendar month. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `lag`, `aggregation` |
| Autocorrelation function · `acf` | Compare correlations between an evenly spaced series and its lags. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `lag`, `aggregation` |
| Partial autocorrelation function · `pacf` | Estimate lag effects after controlling for intervening lags. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `lag`, `aggregation` |
| Lag plot · `lag` | Inspect the relationship between observations separated by the chosen lag. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `lag`, `aggregation` |
| Lag correlation heatmap · `lag_heatmap` | Compare relationships among successive lagged versions. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `lag`, `aggregation` |
| Cross-correlation · `cross_correlation` | Compare two equally spaced series at positive and negative lags. | `time:time`, `y:num`, `x:num` | `color:cat` | `frequency`, `period`, `lag`, `aggregation` |
| Calendar heatmap · `calendar` | Inspect daily aggregates organized by ISO week and day. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `lag`, `aggregation` |
| Time-based aggregation · `resampling` | Compare values aggregated by time bucket. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `lag`, `aggregation` |
| Forecast versus actual · `forecast` | Compare uploaded predictions and actual values by timestamp. | `time:time`, `y:num`, `x:num` | `color:cat` | `frequency`, `period`, `lag`, `aggregation` |
| Prediction interval · `prediction_interval` | Display uploaded lower and upper bounds around a forecast. | `time:time`, `y:num`, `lower:num`, `upper:num` | `x:num` | `frequency`, `period`, `lag`, `aggregation` |

## Price & Finance

| Chart and ID | Purpose | Required inputs | Optional inputs | Settings |
| --- | --- | --- | --- | --- |
| Price line chart · `price_line` | Inspect observed asset prices or cloud rates over time. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Price area chart · `price_area` | Compare price or rate ranges over time. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Step price chart · `price_step` | Highlight discrete price and tariff changes. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Candlestick · `candle` | Read the supplied open, high, low and close for each period. | `time:time`, `open:num`, `high:num`, `low:num`, `close:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| OHLC chart · `ohlc` | Inspect open, high, low and close using financial bars. | `time:time`, `open:num`, `high:num`, `low:num`, `close:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Heikin-Ashi · `heikin_ashi` | Compare smoothed candles calculated from valid OHLC data. | `time:time`, `open:num`, `high:num`, `low:num`, `close:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| High–low range · `high_low` | Inspect observed bounds through time. | `time:time`, `high:num`, `low:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Price and volume · `price_volume` | Compare price and reported volume in synchronized panels. | `time:time`, `y:num`, `volume:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Multi-asset price comparison · `assets` | Compare assets or cloud providers on a shared value scale. | `time:time`, `y:num`, `color:cat` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Normalized price comparison · `normalized` | Compare series rebased to 100 at their first positive observation. | `time:time`, `y:num`, `color:cat` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Simple moving average · `sma` | Inspect the arithmetic mean over a trailing window. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Exponential moving average · `ema` | Inspect a moving average with exponentially declining weights. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Weighted moving average · `wma` | Inspect a trailing average with linearly increasing weights. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Bollinger Bands · `bollinger` | Compare a moving average with bands defined by rolling standard deviation. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Cumulative VWAP · `vwap` | Compare price with cumulative volume-weighted average price. | `time:time`, `y:num`, `volume:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Relative Strength Index · `rsi` | Compare smoothed gains and losses on a scale from 0 to 100. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| MACD · `macd` | Compare exponential moving averages with a signal line and histogram. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Stochastic oscillator · `stochastic` | Place the closing price within its recent high–low range. | `time:time`, `high:num`, `low:num`, `close:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Average True Range · `atr` | Measure price variation including changes across adjacent periods. | `time:time`, `high:num`, `low:num`, `close:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Average Directional Index · `adx` | Estimate trend strength from smoothed directional movement. | `time:time`, `high:num`, `low:num`, `close:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| On-Balance Volume · `obv` | Accumulate signed volume according to successive price changes. | `time:time`, `y:num`, `volume:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Ichimoku cloud · `ichimoku` | Compare rolling high–low midpoints and displaced leading spans. | `time:time`, `high:num`, `low:num`, `close:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Period returns · `returns` | Measure percentage change between consecutive observations. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Log returns · `log_returns` | Measure log price change between consecutive observations. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Cumulative returns · `cumulative_returns` | Compare compounded changes since the first observation. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Rolling returns · `rolling_returns` | Compare percentage changes over a trailing period. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Rolling volatility · `rolling_volatility` | Compare trailing standard deviation of period returns. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Annualized volatility · `annualized_volatility` | Scale return volatility using the supplied periods per year. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Maximum drawdown · `maximum_drawdown` | Compare worst peak-to-trough declines across series. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Drawdown area · `drawdown` | Inspect distance from each series' running peak. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Return distribution · `return_distribution` | Inspect the shape and concentration of realized period returns. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Return histogram · `return_histogram` | Compare counts of period returns in common bins. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Risk–return scatter · `risk_return` | Compare observed mean return and variability across groups. | `time:time`, `y:num`, `color:cat` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Correlation between assets · `asset_correlation` | Compare correlations of returns observed on matching periods. | `time:time`, `y:num`, `color:cat` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Rolling return correlation · `rolling_correlation` | Compare two series' return correlations on shared periods. | `time:time`, `y:num`, `x:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Return heatmap · `return_heatmap` | Inspect period changes across assets or rate series. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Monthly performance heatmap · `monthly_performance` | Compound period changes by calendar year and month. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Calendar performance heatmap · `calendar_performance` | Inspect observed daily compounded changes in calendar order. | `time:time`, `y:num` | `color:cat` | `frequency`, `period`, `annual_periods`, `deviation`, `bins` |
| Cloud rates by provider and region · `cloud_price_mix` | Compare typical rates by provider and region within a comparable SKU and unit. | `x:cat`, `color:cat`, `y:num` | — | `aggregation`, `sort`, `normalization` |

## Model analysis

The model catalog is filtered by the completed run and artifact availability.

| Group | Charts |
| --- | --- |
| Classification | Confusion matrix, normalized confusion matrix, ROC, precision–recall, lift, gains, calibration, confidence, class probabilities, two-feature decision surface |
| Regression | Actual vs. predicted, residuals, residual distribution, prediction error, residual by feature, group error |
| Clustering | Cluster scatter, sizes and centroids, silhouette scores and distributions, cluster distances, stored PCA/t-SNE/UMAP projections, PCA explained variance and feature contribution |
| Comparison | Metric comparison, CV box and violin, training duration, performance vs. duration, ranking, hyperparameter sensitivity, learning and validation curves |
| Ablation | Baseline and variants, paired differences, feature removal and addition, preprocessing comparison and hyperparameter impact |
| Explainability | SHAP summary, beeswarm, waterfall and dependence, permutation importance, partial dependence and ICE |

See the [scope notes](EDA_STUDIO.md#scale-and-scope) for older classifier artifacts and regression prediction intervals.
