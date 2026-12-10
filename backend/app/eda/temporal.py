"""Time-series and price analytics with explicit calendar and input semantics."""

import numpy as np
import pandas as pd

from .core import POINT_LIMIT, groups, heat, line, numeric, plot, points, time_values, trace

FREQ_DAYS = {"h": 1 / 24, "D": 1, "W": 7, "MS": 28, "QS": 89, "YS": 365}
PRICE_BOUNDS = {"open": "first", "close": "last", "high": "max", "low": "min", "volume": "sum"}
RETURNS = {
    "returns",
    "log_returns",
    "cumulative_returns",
    "rolling_returns",
    "rolling_volatility",
    "annualized_volatility",
    "maximum_drawdown",
    "drawdown",
    "return_distribution",
    "return_histogram",
    "risk_return",
    "asset_correlation",
    "rolling_correlation",
    "return_heatmap",
    "monthly_performance",
    "calendar_performance",
}


def aggregate_time(block, frequency, aggregation):
    aggregation = aggregation if aggregation != "count" else "mean"
    rules = {column: PRICE_BOUNDS.get(column, aggregation) for column in block}

    def apply(grouped):
        result = grouped.agg(rules)
        if "volume" in result:
            result["volume"] = grouped.volume.sum(min_count=1)
        return result

    if frequency == "native":
        return apply(block.groupby(level=0, sort=True)) if block.index.has_duplicates else block
    buckets = (block.index.max() - block.index.min()) / pd.Timedelta(days=FREQ_DAYS[frequency])
    if buckets > 100_000:
        raise ValueError("The selected frequency would create over 100,000 time buckets. Choose a coarser frequency.")
    return apply(block.resample(frequency))


def make_series(frame, spec, finance=False):
    fields = spec.columns
    output, notes = {}, []
    for name, group in groups(frame, spec):
        dates = time_values(group[fields["time"]], spec.date_format)
        values = {role: numeric(group[column]) for role, column in fields.items() if role not in {"time", "color"}}
        block = pd.DataFrame(values, index=group.index)
        invalid_time = dates.isna().sum()
        block.index = pd.DatetimeIndex(dates)
        block = block.loc[block.index.notna()].sort_index(kind="stable")
        if block.empty:
            continue
        repeats = int(block.index.duplicated().sum())
        frequency = spec.frequency
        if spec.chart in {"calendar", "calendar_performance"} and frequency == "native":
            frequency = "D"
        if spec.chart == "resampling" and frequency == "native":
            frequency = "MS"
        if finance and {"open", "high", "low", "close"} <= set(block):
            columns = block[["open", "high", "low", "close"]]
            valid = (
                columns.notna().all(axis=1)
                & (columns.high >= columns[["open", "close", "low"]].max(axis=1))
                & (columns.low <= columns[["open", "close", "high"]].min(axis=1))
            )
            if not valid.all():
                notes.append(f"{name or 'Series'}: excluded {int((~valid).sum())} rows with invalid OHLC bounds.")
            block = block.loc[valid]
        if {"high", "low"} <= set(block) and not {"open", "close"} <= set(block):
            valid = block.high >= block.low
            if "close" in block:
                valid &= block.close.between(block.low, block.high)
            if not valid.all():
                notes.append(f"{name or 'Series'}: excluded {int((~valid).sum())} rows with invalid high/low values.")
            block = block.loc[valid]
        if block.empty:
            continue
        if "volume" in block:
            invalid = (block.volume < 0).sum()
            if invalid:
                notes.append(f"{name or 'Series'}: ignored {invalid} negative volume values.")
                block["volume"] = block.volume.where(block.volume >= 0)
        block = aggregate_time(block, frequency, spec.aggregation)
        inferred = pd.infer_freq(block.index) if len(block) >= 3 else None
        marker = name or "Series"
        irregular = inferred is None and len(block) >= 3
        empty = int(block.isna().all(axis=1).sum())
        if irregular or repeats or invalid_time or empty or frequency != "native":
            notes.append(
                f"{marker}: {invalid_time} invalid timestamps, {repeats} duplicate timestamps combined, "
                f"{empty} empty buckets. Grid: {inferred or ('irregular/unresolved' if irregular else 'short series')}."
            )
        output[name] = block
    if not output:
        raise ValueError("No valid observations with the selected timestamp and value columns remain.")
    return output, notes


def rows_from(series):
    rows = []
    for name, block in series.items():
        values = block.copy(deep=False)
        values.insert(0, "timestamp", values.index)
        values.insert(1, "series", name)
        rows.append(values.reset_index(drop=True))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def canvas_rows(block, limit):
    if len(block) <= limit:
        return block
    metric = block.select_dtypes(include="number").columns
    if not len(metric):
        return block.iloc[np.unique(np.linspace(0, len(block) - 1, limit, dtype=int))]
    ys = block[metric[0]].to_numpy(dtype=float)
    indices = {0, len(block) - 1}
    for indexes in np.array_split(np.arange(1, len(block) - 1), max(1, (limit - 2) // 2)):
        values = ys[indexes]
        if np.isfinite(values).any():
            indices.update([indexes[np.nanargmin(values)], indexes[np.nanargmax(values)]])
        elif len(indexes):
            indices.add(indexes[0])
    return block.iloc[sorted(indices)]


def result_lines(series, opts, *, modes=None, extra_layout=None, notes=()):
    modes = modes or {}
    canvas = {name: canvas_rows(block, max(60, POINT_LIMIT // len(series))) for name, block in series.items()}
    traces = []
    for name, block in canvas.items():
        for key in block:
            name_ = f"{name} · {key}" if name else key
            options = modes.get(key, {})
            if options.get("type") == "bar":
                traces.append(
                    trace(
                        "bar",
                        name=name_,
                        x=block.index,
                        y=block[key].to_numpy(),
                        **{k: v for k, v in options.items() if k != "type"},
                    )
                )
            else:
                traces.append(line(block.index, block[key].to_numpy(), name_, **options))
    shown, total = (sum(map(len, mapping.values())) for mapping in (canvas, series))
    limits = (
        {"shown": shown, "total": total, "method": "Time-ordered min/max display; full series in CSV"}
        if shown < total
        else None
    )
    return plot(
        traces,
        rows_from(series),
        sample=limits,
        notes=notes,
        layout={"xaxis": {"type": "date", "rangeslider": {"visible": not extra_layout}}, **(extra_layout or {})},
    )


def require_regular(series, minimum):
    if len(series) < minimum or len(series) < 3:
        raise ValueError(f"Use at least {minimum} complete observations.")
    if pd.infer_freq(series.index) is None or series.isna().any():
        raise ValueError(
            "This method requires an equally spaced series without empty intervals. Resample or filter to a complete interval."
        )
    return series.to_numpy(dtype=float)


def correlogram(values, max_lag):
    centered = values - values.mean()
    base = np.dot(centered, centered)
    if base <= 0:
        raise ValueError("Correlation requires a nonconstant series.")
    return np.array([np.dot(centered[step:], centered[: len(centered) - step]) / base for step in range(max_lag + 1)])


def acf_chart(block, spec, notes):
    series = block.y
    order = min(spec.period, len(series) // 3)
    v = require_regular(series, 9)
    acf = correlogram(v, order)
    if spec.chart == "pacf":
        from scipy.linalg import solve_toeplitz

        acf = np.r_[1.0, [solve_toeplitz(acf[:k], acf[1 : k + 1])[-1] for k in range(1, order + 1)]]
    lags = np.arange(order + 1)
    limit = 1.96 / np.sqrt(len(v))
    return plot(
        [
            trace("bar", x=lags, y=acf),
            line([0, order], [limit, limit], "Approx. 95%"),
            line([0, order], [-limit, -limit], "Approx. 95%"),
        ],
        [{"lag": step, "coefficient": value} for step, value in zip(lags, acf, strict=True)],
        notes=[*notes, "Confidence lines are white-noise reference bounds. PACF uses Yule–Walker."],
    )


def calendar_heat(series, title, *, monthly=False, notes=()):
    output = []
    for name, values in series.items():
        if monthly:
            grouped = values.groupby([values.index.year, values.index.month]).apply(
                lambda x: (1 + x.dropna()).prod() - 1 if x.notna().any() else np.nan
            )
            matrix = grouped.unstack().reindex(columns=range(1, 13))
        else:
            # ISO weeks are keyed by their Monday, so dates from different years never collide.
            week = (values.index.normalize() - pd.to_timedelta(values.index.weekday, unit="D")).strftime("%Y-%m-%d")
            date = pd.DataFrame({"week": week, "weekday": values.index.weekday, "value": values.to_numpy()})
            matrix = date.pivot_table(index="weekday", columns="week", values="value", aggfunc="mean").reindex(range(7))
        maximum = 150
        shown = matrix.iloc[:, -maximum:]
        x, y = shown.columns.tolist(), shown.index.tolist()
        if not monthly:
            y = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        output.append(
            (
                heat(
                    x,
                    y,
                    shown.to_numpy(),
                    name=name or title,
                    colorscale="RdBu",
                    zmid=0 if title != "Calendar values" else None,
                ),
                matrix,
            )
        )
    first, matrix = output[0]
    rows = rows_from({name: values.rename(title).to_frame() for name, values in series.items()})
    if monthly:
        rows = [
            {"year": year, "month": month, "return": matrix.loc[year, month]}
            for year in matrix.index
            for month in matrix.columns
        ]
    return plot(
        [first],
        rows,
        notes=[
            *notes,
            *(["Calendar view shows up to 150 recent weeks."] if not monthly and matrix.shape[1] > 150 else []),
        ],
    )


def time_chart(frame, spec):
    blocks, notes = make_series(frame, spec)
    kind = spec.chart
    single = {"acf", "pacf", "lag", "lag_heatmap", "calendar", "cross_correlation", "seasonal"}
    if kind in single and len(blocks) != 1:
        raise ValueError("Filter to one series for this calculation.")
    block = next(iter(blocks.values()))
    if kind in {"acf", "pacf"}:
        return acf_chart(block, spec, notes)
    if kind == "cross_correlation":
        require_regular(block.y, 9)
        require_regular(block.x, 9)
        lags = range(-min(spec.lag, len(block) // 3), min(spec.lag, len(block) // 3) + 1)
        values = [block.y.corr(block.x.shift(k)) for k in lags]
        return plot(
            [trace("bar", x=list(lags), y=values)],
            [{"lag": k, "correlation": c} for k, c in zip(lags, values, strict=True)],
            notes=notes,
        )
    if kind == "lag":
        require_regular(block.y, max(4, spec.lag + 2))
        pair = block.assign(lag=block.y.shift(spec.lag)).dropna()
        display = canvas_rows(pair, POINT_LIMIT)
        return plot(
            [points(display.lag.to_numpy(), display.y.to_numpy())],
            rows_from({"": pair}),
            notes=notes,
            sample={"shown": len(display), "total": len(pair), "method": "Time-ordered display"}
            if len(pair) > len(display)
            else None,
        )
    if kind == "lag_heatmap":
        require_regular(block.y, max(9, spec.lag + 3))
        matrix = pd.DataFrame({f"Lag {k}": block.y.shift(k) for k in range(min(spec.lag, 16) + 1)}).corr()
        return plot(
            [
                heat(
                    matrix.columns.tolist(),
                    matrix.index.tolist(),
                    matrix.to_numpy(),
                    zmin=-1,
                    zmax=1,
                    colorscale="RdBu",
                )
            ],
            matrix.reset_index().to_dict("records"),
            notes=notes,
        )
    if kind == "calendar":
        if not block.index.is_normalized or block.index.duplicated().any():
            raise ValueError("Select a daily frequency for the calendar view.")
        return calendar_heat({"": block.y}, "Calendar values", notes=notes)
    if kind == "seasonality":
        traces, rows = [], []
        for label, values in blocks.items():
            for month, series in values.y.groupby(values.index.month):
                observed = series.dropna()
                quantile = observed.quantile([0.25, 0.5, 0.75])
                traces.append(
                    trace(
                        "box",
                        name=f"{label} {month}".strip(),
                        q1=[quantile.loc[0.25]],
                        median=[quantile.loc[0.5]],
                        q3=[quantile.loc[0.75]],
                        lowerfence=[observed.min()],
                        upperfence=[observed.max()],
                    )
                )
                rows.append({"series": label, "month": month, "count": len(observed), "median": observed.median()})
        return plot(traces, rows, notes=notes)
    output, modes, layout = {}, {}, None
    for name, values in blocks.items():
        y = values.y
        window = y.rolling(spec.period)
        if kind == "seasonal":
            samples = require_regular(y, spec.period * 2)
            trend = y.rolling(spec.period, center=True).mean()
            detrended = (y - trend).groupby(np.arange(len(y)) % spec.period).mean()
            detrended = detrended - detrended.mean()
            seasonal = detrended.to_numpy()[np.arange(len(samples)) % spec.period]
            output[name] = pd.DataFrame(
                {"Observed": y, "Trend": trend, "Seasonal": seasonal, "Residual": y - trend - seasonal}
            )
        elif kind.startswith("rolling_"):
            f = {
                "rolling_mean": window.mean,
                "rolling_median": window.median,
                "rolling_std": window.std,
                "rolling_variance": window.var,
            }[kind]
            output[name] = pd.DataFrame({"Observed": y, "Rolling statistic": f()})
        elif kind == "trend":
            valid = y.dropna()
            if len(valid) < 2:
                raise ValueError("Trend estimation requires two finite observations.")
            coords = (valid.index - valid.index.min()).total_seconds() / 86400
            slope, intercept = np.polyfit(coords, valid.to_numpy(), 1)
            output[name] = pd.DataFrame(
                {"Observed": y, "Trend": intercept + slope * (y.index - valid.index.min()).total_seconds() / 86400}
            )
        elif kind == "forecast":
            output[name] = values.rename(columns={"y": "Actual", "x": "Forecast"})
        elif kind == "prediction_interval":
            if (values.lower > values.upper).any():
                raise ValueError("Each lower interval bound must be at or below its upper bound.")
            interval = values.rename(columns={"y": "Forecast", "x": "Actual", "lower": "Lower", "upper": "Upper"})
            output[name] = interval[[key for key in ("Lower", "Upper", "Forecast", "Actual") if key in interval]]
            modes["Upper"] = {"fill": "tonexty", "fillcolor": "rgba(152,115,245,.22)"}
        else:
            output[name] = values.rename(columns={"y": spec.columns["y"]})
            if kind == "time_area":
                modes[spec.columns["y"]] = {"fill": "tozeroy"}
    return result_lines(output, spec, modes=modes, extra_layout=layout, notes=notes)


def wilder(values, period):
    """Wilder smoothing seeds with the first complete contiguous arithmetic mean."""
    series = np.asarray(values, dtype=float)
    result = np.full(len(series), np.nan)
    previous, count, total = np.nan, 0, 0.0
    for i, value in enumerate(series):
        if not np.isfinite(value):
            previous, count, total = np.nan, 0, 0.0
            continue
        if count < period:
            count += 1
            total += value
            if count == period:
                previous = total / period
        else:
            previous += (value - previous) / period
        result[i] = previous
    return pd.Series(result, index=values.index)


def indicators(values, spec):
    kind, period = spec.chart, spec.period
    y = values["y"] if "y" in values else values.close
    rolling = y.rolling(period)
    frame = {"Price": y}
    if kind == "sma":
        frame["SMA"] = rolling.mean()
    elif kind == "ema":
        frame["EMA"] = y.ewm(span=period, adjust=False, min_periods=period).mean()
    elif kind == "wma":
        weight = np.arange(1, period + 1)
        frame["WMA"] = rolling.apply(lambda a: np.dot(a, weight) / weight.sum(), raw=True)
    elif kind == "bollinger":
        m, s = rolling.mean(), rolling.std(ddof=0)
        frame = {"Lower": m - spec.deviation * s, "Upper": m + spec.deviation * s, "SMA": m, **frame}
    elif kind == "vwap":
        vol = values.volume.where(y.notna())
        frame["VWAP"] = (y * vol).cumsum() / vol.cumsum().replace(0, np.nan)
    elif kind == "rsi":
        changes = y.diff()
        up = wilder(changes.clip(lower=0), period)
        down = wilder(-changes.clip(upper=0), period)
        rsi = 100 * up / (up + down).replace(0, np.nan)
        frame["RSI"] = rsi.mask(up.eq(0) & down.eq(0), 50)
    elif kind == "macd":
        fast = max(2, round(period * 12 / 26))
        slow = max(fast + 1, period)
        signal_window = max(2, round(period * 9 / 26))
        difference = (
            y.ewm(span=fast, adjust=False, min_periods=fast).mean()
            - y.ewm(span=slow, adjust=False, min_periods=slow).mean()
        )
        signal = difference.ewm(span=signal_window, adjust=False, min_periods=signal_window).mean()
        frame.update(MACD=difference, Signal=signal, Histogram=difference - signal)
    elif kind == "stochastic":
        low, high = values.low.rolling(period).min(), values.high.rolling(period).max()
        oscillator = 100 * (y - low) / (high - low).replace(0, np.nan)
        frame.update(K=oscillator, D=oscillator.rolling(3).mean())
    elif kind in {"atr", "adx"}:
        previous = y.shift()
        true_range = pd.concat(
            [values.high - values.low, (values.high - previous).abs(), (values.low - previous).abs()], axis=1
        ).max(axis=1)
        atr = wilder(true_range, period)
        frame["ATR"] = atr
        if kind == "adx":
            up, down = values.high.diff(), -values.low.diff()
            plus = 100 * wilder(up.where((up > down) & (up > 0), 0).where(up.notna()), period) / atr.replace(0, np.nan)
            minus = (
                100
                * wilder(down.where((down > up) & (down > 0), 0).where(down.notna()), period)
                / atr.replace(0, np.nan)
            )
            dx = 100 * (plus - minus).abs() / (plus + minus).replace(0, np.nan)
            frame = {"Price": y, "ADX": wilder(dx, period), "+DI": plus, "-DI": minus}
    elif kind == "obv":
        sign = np.sign(y.diff())
        if len(sign):
            sign.iloc[0] = 0
        frame["OBV"] = (sign * values.volume).cumsum()
    elif kind == "ichimoku":

        def midpoint(length):
            return (values.high.rolling(length).max() + values.low.rolling(length).min()) / 2

        conversion = midpoint(max(2, round(period * 9 / 26)))
        base = midpoint(period)
        frame = {
            "Span A": ((conversion + base) / 2).shift(period),
            "Span B": midpoint(period * 2).shift(period),
            "Conversion": conversion,
            "Base": base,
            "Price": y,
        }
    return pd.DataFrame(frame)


def heikin_ashi(values):
    out = values[["open", "high", "low", "close"]].dropna().copy()
    if out.empty:
        return out
    close = out.mean(axis=1).to_numpy()
    open_ = np.empty(len(close))
    open_[0] = (out.open.iloc[0] + out.close.iloc[0]) / 2
    for i in range(1, len(close)):
        open_[i] = (open_[i - 1] + close[i - 1]) / 2
    return out.assign(
        open=open_,
        close=close,
        high=np.maximum.reduce([out.high, open_, close]),
        low=np.minimum.reduce([out.low, open_, close]),
    )


def asset_returns(blocks, spec, notes):
    kind = spec.chart
    prices = {name: group.y.where(group.y > 0) for name, group in blocks.items()}
    changes = {name: values.pct_change(fill_method=None) for name, values in prices.items()}
    notes = [
        *notes,
        "Returns use adjacent available periods, with no forward fill. Nonpositive prices produce missing returns.",
        "Annualization uses the selected periods per year; the appropriate count depends on the sampling frequency.",
    ]
    if kind in {"return_heatmap", "asset_correlation", "risk_return"}:
        matrix = pd.concat(changes, axis=1)
        if kind == "risk_return":
            rows = [
                {
                    "asset": name,
                    "mean_period_return": series.mean(),
                    "period_volatility": series.std(),
                    "periods": int(series.count()),
                }
                for name, series in changes.items()
            ]
            return plot(
                [
                    points(
                        [row["period_volatility"] for row in rows],
                        [row["mean_period_return"] for row in rows],
                        text=[row["asset"] for row in rows],
                    )
                ],
                rows,
                notes=notes,
            )
        if kind == "asset_correlation":
            if len(changes) < 2:
                raise ValueError("Asset correlation requires at least two series sharing some timestamps.")
            matrix = matrix.corr(min_periods=3)
            if not np.isfinite(matrix.to_numpy()[~np.eye(len(matrix), dtype=bool)]).any():
                raise ValueError(
                    "Asset correlation requires overlapping nonconstant return series (at least three pairs)."
                )
        # Keep time-axis matrix data bounded in the canvas but export the full grid.
        grid = matrix if kind == "asset_correlation" else canvas_rows(matrix, min(480, POINT_LIMIT))
        return plot(
            [heat(grid.columns.astype(str).tolist(), grid.index, grid.to_numpy(), colorscale="RdBu", zmid=0)],
            matrix.reset_index().to_dict("records"),
            notes=notes,
        )
    if kind in {"monthly_performance", "calendar_performance"}:
        if len(changes) != 1:
            raise ValueError("Filter to a single asset or cloud rate before creating a calendar.")
        return calendar_heat(changes, "Return", monthly=kind == "monthly_performance", notes=notes)
    if kind in {"return_distribution", "return_histogram"}:
        traces, rows = [], []
        for name, series in changes.items():
            valid = series.dropna()
            if valid.empty:
                continue
            count, edges = np.histogram(valid, bins=spec.bins)
            widths = np.diff(edges)
            y = count / (widths * len(valid)) if kind == "return_distribution" else count
            centers = (edges[1:] + edges[:-1]) / 2
            traces.append(trace("bar", x=centers, y=y, width=widths, name=name, opacity=0.7))
            rows.extend(
                {"asset": name, "left": a, "right": b, "count": c, "height": d}
                for a, b, c, d in zip(edges[:-1], edges[1:], count, y, strict=True)
            )
        return plot(traces, rows, layout={"barmode": "overlay"}, notes=notes)
    output, summary = {}, []
    for name, price in prices.items():
        change = changes[name]
        valid = price.dropna()
        if valid.empty:
            continue
        drawdown = price / price.cummax() - 1
        if kind == "maximum_drawdown":
            summary.append({"asset": name or "Series", "maximum_drawdown": drawdown.min()})
            continue
        if kind == "rolling_correlation":
            second = blocks[name].x.where(blocks[name].x > 0).pct_change(fill_method=None)
            value = change.rolling(spec.period).corr(second)
        elif kind == "returns":
            value = change
        elif kind == "log_returns":
            value = np.log(price).diff()
        elif kind == "cumulative_returns":
            value = price / valid.iloc[0] - 1
        elif kind == "rolling_returns":
            value = price.pct_change(periods=spec.period, fill_method=None)
        elif kind in {"rolling_volatility", "annualized_volatility"}:
            value = change.rolling(spec.period).std()
            if kind == "annualized_volatility":
                value = value * np.sqrt(spec.annual_periods)
        else:
            value = drawdown
        output[name] = value.rename(kind.replace("_", " ").title()).to_frame()
    if kind == "maximum_drawdown":
        return plot(
            [trace("bar", x=[row["asset"] for row in summary], y=[row["maximum_drawdown"] for row in summary])],
            summary,
            notes=notes,
        )
    modes = {"Drawdown": {"fill": "tozeroy"}} if kind == "drawdown" else {}
    return result_lines(
        output,
        spec,
        modes=modes,
        notes=notes,
        extra_layout={"yaxis": {"tickformat": ".1%"}} if kind not in {"rolling_correlation", "log_returns"} else None,
    )


def finance_chart(frame, spec):
    blocks, notes = make_series(frame, spec, finance=True)
    kind = spec.chart
    notes.append(
        "Compare prices in the same currency and unit. Filter cloud tariffs to comparable billing terms and SKUs."
    )
    if kind in RETURNS:
        return asset_returns(blocks, spec, notes)
    if kind in {"candle", "ohlc", "heikin_ashi"}:
        values = {
            name: heikin_ashi(block) if kind == "heikin_ashi" else block.dropna() for name, block in blocks.items()
        }
        limit = max(50, POINT_LIMIT // len(values))
        display = {name: canvas_rows(block, limit) for name, block in values.items()}
        reduced, total = sum(map(len, display.values())), sum(map(len, values.values()))
        return plot(
            [
                trace(
                    "ohlc" if kind == "ohlc" else "candlestick",
                    x=block.index,
                    name=name or kind,
                    **{col: block[col].to_numpy() for col in PRICE_BOUNDS if col != "volume"},
                )
                for name, block in display.items()
            ],
            rows_from(values),
            notes=notes,
            sample={"shown": reduced, "total": total, "method": "Time-ordered display"} if reduced < total else None,
            layout={"xaxis": {"type": "date", "rangeslider": {"visible": True}}},
        )
    modes, layout = {}, None
    if kind == "high_low":
        output = {name: block[["low", "high"]] for name, block in blocks.items()}
        modes["high"] = {"fill": "tonexty"}
    elif kind == "normalized":
        output = {}
        for name, block in blocks.items():
            positive = block.y[block.y > 0]
            if len(positive):
                output[name] = (block.y / positive.iloc[0] * 100).rename("Index (base 100)").to_frame()
    elif kind == "price_volume":
        output = {name: block.rename(columns={"y": "Price", "volume": "Volume"}) for name, block in blocks.items()}
        modes["Volume"] = {"type": "bar", "yaxis": "y2", "opacity": 0.65}
        layout = {"yaxis": {"domain": [0.27, 1]}, "yaxis2": {"domain": [0, 0.22], "title": "Volume"}}
    elif kind in {"price_step", "price_line", "price_area", "assets"}:
        key = spec.columns["y"]
        output = {name: block.rename(columns={"y": key}) for name, block in blocks.items()}
        if kind == "price_step":
            modes[key] = {"line": {"shape": "hv"}}
        elif kind == "price_area":
            modes[key] = {"fill": "tozeroy"}
    else:
        output = {name: indicators(block, spec) for name, block in blocks.items()}
        if kind in {"rsi", "macd", "stochastic", "atr", "adx", "obv"}:
            layout = {"yaxis": {"domain": [0.38, 1]}, "yaxis2": {"domain": [0, 0.33], "title": kind.upper()}}
            modes = {
                column: {"yaxis": "y2", **({"type": "bar"} if column == "Histogram" else {})}
                for col in output.values()
                for column in col
                if column != "Price"
            }
        if kind in {"bollinger", "ichimoku"}:
            modes["Upper" if kind == "bollinger" else "Span B"] = {
                "fill": "tonexty",
                "fillcolor": "rgba(152,115,245,.22)",
            }
        notes.append("Rolling/indicator windows count observations or resampled bins. Warm-up values remain missing.")
    return result_lines(output, spec, modes=modes, extra_layout=layout, notes=notes)
