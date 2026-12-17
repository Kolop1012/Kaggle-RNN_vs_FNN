import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


KEY_COLUMNS = ["store_nbr", "family"]
SEQUENCE_LENGTH = 28
LAGS = (1, 7, 14, 28)
NUMERIC_FEATURES = [
    "onpromotion",
    "oil_price",
    "days_since_start",
    "day_of_week",
    "day_of_month",
    "month",
    "is_weekend",
    "is_national_holiday",
]
CATEGORICAL_FEATURES = [
    "store_nbr",
    "family",
    "city",
    "state",
    "type",
    "cluster",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
LAG_FEATURES = [
    "sales_lag_1",
    "sales_lag_7",
    "sales_lag_14",
    "sales_lag_28",
    "sales_mean_7",
]
FNN_FEATURE_COLUMNS = FEATURE_COLUMNS + LAG_FEATURES
FNN_NUMERIC_FEATURES = NUMERIC_FEATURES + LAG_FEATURES


def parse_args():
    parser = argparse.ArgumentParser(
        description="Vergleicht FNN und RNN auf dem Kaggle-Datensatz Store Sales."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("store-sales-time-series-forecasting"),
        help="Ordner mit train.csv, test.csv und den Kaggle-Zusatzdateien",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/vergleich_fnn_rnn.png"),
        help="Pfad für die Vergleichsgrafik",
    )
    parser.add_argument(
        "--java-results",
        type=Path,
        default=Path("output/results.csv"),
        help="CSV mit den Java-Testdaten (date,actual,fnn,rnn)",
    )
    parser.add_argument(
        "--java-output",
        type=Path,
        default=Path("output/vergleich_java_fnn_rnn.png"),
        help="Pfad für die Java-Vergleichsgrafik",
    )
    parser.add_argument(
        "--train-days",
        type=int,
        default=365,
        help="Anzahl Trainingstage vor dem Validierungszeitraum",
    )
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=30000,
        help="Maximale zufällige Trainingsstichprobe für beide Modelle",
    )
    parser.add_argument(
        "--max-series",
        type=int,
        default=200,
        help="Maximale Anzahl Store-/Familien-Zeitreihen in der Validierung",
    )
    parser.add_argument(
        "--epochs", type=int, default=20, help="Trainingsepochen für FNN und RNN"
    )
    parser.add_argument("--seed", type=int, default=42, help="Zufalls-Seed")
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Grafik speichern, aber nicht in einem Fenster anzeigen",
    )
    return parser.parse_args()


def load_training_window(data_dir, start_date):
    train_path = data_dir / "train.csv"
    if not train_path.is_file():
        raise SystemExit("train.csv nicht gefunden: {}".format(train_path))

    columns = ["date", "store_nbr", "family", "sales", "onpromotion"]
    chunks = []
    for chunk in pd.read_csv(
        train_path, usecols=columns, parse_dates=["date"], chunksize=250_000
    ):
        selected = chunk.loc[chunk["date"] >= start_date]
        if not selected.empty:
            chunks.append(selected)
    if not chunks:
        raise SystemExit("train.csv enthält keine Zeilen im benötigten Zeitraum.")
    return pd.concat(chunks, ignore_index=True)


def load_external_features(data_dir, start_date, end_date):
    required_files = ["stores.csv", "oil.csv", "holidays_events.csv"]
    missing = [name for name in required_files if not (data_dir / name).is_file()]
    if missing:
        raise SystemExit(
            "Fehlende Kaggle-Dateien im Ordner {}: {}".format(
                data_dir, ", ".join(missing)
            )
        )

    stores = pd.read_csv(data_dir / "stores.csv")
    stores["store_nbr"] = stores["store_nbr"].astype(int)
    stores["cluster"] = stores["cluster"].astype(str)

    oil = pd.read_csv(data_dir / "oil.csv", parse_dates=["date"])
    oil = oil.dropna(subset=["dcoilwtico"]).sort_values("date")
    calendar = pd.date_range(start_date, end_date, freq="D")
    oil_values = (
        oil.set_index("date")["dcoilwtico"]
        .reindex(calendar)
        .ffill()
        .bfill()
        .fillna(0.0)
    )
    oil_lookup = oil_values.to_dict()

    holidays = pd.read_csv(
        data_dir / "holidays_events.csv", parse_dates=["date"]
    )
    national_holidays = set(
        holidays.loc[holidays["locale"] == "National", "date"].dt.normalize()
    )

    return stores, oil_lookup, national_holidays


def add_calendar_features(frame, stores, oil_lookup, national_holidays, start_date):
    frame = frame.merge(stores, on="store_nbr", how="left", validate="many_to_one")
    frame["onpromotion"] = frame["onpromotion"].fillna(0)
    frame["oil_price"] = frame["date"].map(oil_lookup).fillna(0.0)
    frame["days_since_start"] = (frame["date"] - start_date).dt.days
    frame["day_of_week"] = frame["date"].dt.day_of_week
    frame["day_of_month"] = frame["date"].dt.day
    frame["month"] = frame["date"].dt.month
    frame["is_weekend"] = (frame["day_of_week"] >= 5).astype(int)
    frame["is_national_holiday"] = frame["date"].isin(national_holidays).astype(int)
    return frame


def add_training_lags(frame):
    frame = frame.sort_values(KEY_COLUMNS + ["date"]).copy()
    sales_by_series = frame.groupby(KEY_COLUMNS, sort=False)["sales"]
    for lag in LAGS:
        frame["sales_lag_{}".format(lag)] = sales_by_series.shift(lag)
    frame["sales_mean_7"] = frame.groupby(KEY_COLUMNS, sort=False)["sales"].transform(
        lambda sales: sales.shift(1).rolling(7, min_periods=7).mean()
    )
    return frame


def make_preprocessor(numeric_features):
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, numeric_features),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ]
    )


class FeedForwardNetwork(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, inputs):
        return self.layers(inputs)


def train_fnn(features, targets, epochs, seed):
    torch.manual_seed(seed)
    model = FeedForwardNetwork(features.shape[1])
    inputs = torch.tensor(features, dtype=torch.float32)
    labels = torch.tensor(targets.reshape(-1, 1), dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_function = nn.MSELoss()
    batch_size = min(512, len(inputs))

    model.train()
    for _ in range(epochs):
        for indices in torch.randperm(len(inputs)).split(batch_size):
            predictions = model(inputs[indices])
            loss = loss_function(predictions, labels[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()
    return model


class RecurrentNetwork(nn.Module):
    def __init__(self, static_input_size, hidden_size=32):
        super().__init__()
        self.recurrent = nn.LSTM(
            input_size=1, hidden_size=hidden_size, batch_first=True
        )
        self.output = nn.Sequential(
            nn.Linear(hidden_size + static_input_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, sequences, static_features):
        _, (hidden, _) = self.recurrent(sequences)
        combined = torch.cat((hidden[-1], static_features), dim=1)
        return self.output(combined)


def build_training_sequences(frame, rows):
    series_history = {}
    for key, series in frame.groupby(KEY_COLUMNS, sort=False):
        series = series.sort_values("date")
        series_history[key] = (
            series["date"].to_numpy(dtype="datetime64[ns]"),
            series["sales"].to_numpy(dtype=np.float32),
        )

    sequences = np.empty((len(rows), SEQUENCE_LENGTH, 1), dtype=np.float32)
    for position, row in enumerate(
        rows[KEY_COLUMNS + ["date"]].itertuples(index=False, name=None)
    ):
        key = row[:-1]
        date = np.datetime64(row[-1], "ns")
        dates, sales = series_history[key]
        index = int(np.searchsorted(dates, date))
        if index < SEQUENCE_LENGTH or dates[index] != date:
            raise ValueError("Keine vollständige 28-Tage-Sequenz für Trainingszeile.")
        sequences[position, :, 0] = np.log1p(
            sales[index - SEQUENCE_LENGTH : index]
        )
    return sequences


def train_rnn(sequences, static_features, targets, epochs, seed):
    torch.manual_seed(seed)
    model = RecurrentNetwork(static_features.shape[1])
    sequence_tensor = torch.tensor(sequences, dtype=torch.float32)
    static_tensor = torch.tensor(static_features, dtype=torch.float32)
    target_tensor = torch.tensor(targets.reshape(-1, 1), dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_function = nn.MSELoss()
    batch_size = min(512, len(sequence_tensor))

    model.train()
    for _ in range(epochs):
        for indices in torch.randperm(len(sequence_tensor)).split(batch_size):
            predictions = model(sequence_tensor[indices], static_tensor[indices])
            loss = loss_function(predictions, target_tensor[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()
    return model


def prepare_recursive_features(day, history):
    day = day.sort_values(KEY_COLUMNS).copy()
    lags = {lag: [] for lag in LAGS}
    rolling_means = []
    for row in day[KEY_COLUMNS].itertuples(index=False, name=None):
        past_sales = history[row]
        for lag in LAGS:
            lags[lag].append(past_sales[-lag])
        rolling_means.append(float(np.mean(past_sales[-7:])))
    for lag, values in lags.items():
        day["sales_lag_{}".format(lag)] = values
    day["sales_mean_7"] = rolling_means
    return day


def forecast_validation(
    validation,
    history,
    fnn_preprocessor,
    rnn_preprocessor,
    fnn,
    rnn,
):
    fnn_history = {key: values.copy() for key, values in history.items()}
    rnn_history = {key: values.copy() for key, values in history.items()}
    results = []
    for date, day in validation.groupby("date", sort=True):
        day = day.sort_values(KEY_COLUMNS)
        fnn_day = prepare_recursive_features(day, fnn_history)
        fnn_features = fnn_preprocessor.transform(fnn_day[FNN_FEATURE_COLUMNS])
        if hasattr(fnn_features, "toarray"):
            fnn_features = fnn_features.toarray()
        fnn_features = np.asarray(fnn_features, dtype=np.float32)

        with torch.no_grad():
            fnn_log_sales = fnn(torch.tensor(fnn_features)).squeeze(1).numpy()
        fnn_sales = np.expm1(np.clip(fnn_log_sales, 0, 20))

        rnn_day = day.sort_values(KEY_COLUMNS).copy()
        rnn_sequences = np.asarray(
            [
                np.log1p(rnn_history[key][-SEQUENCE_LENGTH:])
                for key in rnn_day[KEY_COLUMNS].itertuples(index=False, name=None)
            ],
            dtype=np.float32,
        )[:, :, np.newaxis]
        rnn_static = rnn_preprocessor.transform(rnn_day[FEATURE_COLUMNS])
        if hasattr(rnn_static, "toarray"):
            rnn_static = rnn_static.toarray()
        rnn_static = np.asarray(rnn_static, dtype=np.float32)
        with torch.no_grad():
            rnn_log_sales = (
                rnn(
                    torch.tensor(rnn_sequences),
                    torch.tensor(rnn_static),
                )
                .squeeze(1)
                .numpy()
            )
        rnn_sales = np.expm1(np.clip(rnn_log_sales, 0, 20))
        actual_sales = day["sales"].to_numpy(dtype=np.float64)

        results.append(
            pd.DataFrame(
                {
                    "date": date,
                    "actual": actual_sales,
                    "fnn": fnn_sales,
                    "rnn": rnn_sales,
                }
            )
        )
        for key, fnn_value, rnn_value in zip(
            day[KEY_COLUMNS].itertuples(index=False, name=None), fnn_sales, rnn_sales
        ):
            fnn_history[key].append(float(fnn_value))
            rnn_history[key].append(float(rnn_value))
    return pd.concat(results, ignore_index=True)


def plot_results(
    results,
    fnn_rmse,
    rnn_rmse,
    output_path,
    show,
    *,
    rmse_title="Validierungs-RMSE (kleiner ist besser)",
    series_title="Tagesumsatz – Validierungsstichprobe",
):
    daily = results.groupby("date")[["actual", "fnn", "rnn"]].sum()
    figure, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar(
        ["FNN", "RNN"],
        [fnn_rmse, rnn_rmse],
        color=["#4C78A8", "#F58518"],
    )
    axes[0].set_title(rmse_title)
    axes[0].set_ylabel("RMSE pro Store und Produktfamilie")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].plot(daily.index, daily["actual"], marker="o", label="Tatsächlich")
    axes[1].plot(daily.index, daily["fnn"], marker="o", label="FNN")
    axes[1].plot(daily.index, daily["rnn"], marker="o", label="RNN")
    axes[1].set_title(series_title)
    axes[1].set_xlabel("Datum")
    axes[1].set_ylabel("Verkaufte Einheiten der ausgewählten Reihen")
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(figure)


def load_java_results(path):
    if not path.is_file():
        raise SystemExit("Java-Ergebnisdatei nicht gefunden: {}".format(path))
    results = pd.read_csv(path, parse_dates=["date"])
    required = ["date", "actual", "fnn", "rnn"]
    missing = [column for column in required if column not in results.columns]
    if missing:
        raise SystemExit(
            "Java-Ergebnisdatei benötigt die Spalten {}.".format(", ".join(required))
        )
    results = results[required].copy()
    for column in ["actual", "fnn", "rnn"]:
        results[column] = pd.to_numeric(results[column], errors="raise")
    if results.empty:
        raise SystemExit("Java-Ergebnisdatei enthält keine Daten.")
    return results


def main():
    args = parse_args()
    if args.train_days < 1 or args.max_train_rows < 1 or args.max_series < 1:
        raise SystemExit(
            "--train-days, --max-train-rows und --max-series müssen positiv sein."
        )
    if args.epochs < 1:
        raise SystemExit("--epochs muss mindestens 1 sein.")

    data_dir = args.data_dir
    test_path = data_dir / "test.csv"
    if not test_path.is_file():
        raise SystemExit("test.csv nicht gefunden: {}".format(test_path))
    test_dates = pd.read_csv(
        test_path, usecols=["date"], parse_dates=["date"]
    )["date"]
    horizon = test_dates.nunique()
    if horizon < 1:
        raise SystemExit("test.csv enthält keinen gültigen Vorhersagezeitraum.")

    validation_start = test_dates.min() - pd.Timedelta(days=horizon)
    train_start = validation_start - pd.Timedelta(days=args.train_days + max(LAGS))
    train = load_training_window(data_dir, train_start)
    train_end = train["date"].max()
    stores, oil_lookup, national_holidays = load_external_features(
        data_dir, train_start, train_end
    )
    train = add_calendar_features(
        train, stores, oil_lookup, national_holidays, train_start
    )

    available_dates = set(train["date"].unique())
    validation_dates = pd.date_range(
        validation_start, validation_start + pd.Timedelta(days=horizon - 1), freq="D"
    )
    if not all(date in available_dates for date in validation_dates):
        raise SystemExit(
            "Der letzte Trainingszeitraum enthält nicht genügend vollständige "
            "Tage für die Test-Horizont-Validierung."
        )

    supervised = add_training_lags(train)
    training = supervised.loc[
        (supervised["date"] < validation_start)
        & supervised["sales_lag_28"].notna()
        & supervised["sales_mean_7"].notna()
    ]
    if training.empty:
        raise SystemExit("Keine Trainingszeilen mit vollständigen Lag-Werten gefunden.")
    if len(training) > args.max_train_rows:
        training = training.sample(args.max_train_rows, random_state=args.seed)

    fnn_preprocessor = make_preprocessor(FNN_NUMERIC_FEATURES)
    fnn_x_train = fnn_preprocessor.fit_transform(training[FNN_FEATURE_COLUMNS])
    if hasattr(fnn_x_train, "toarray"):
        fnn_x_train = fnn_x_train.toarray()
    fnn_x_train = np.asarray(fnn_x_train, dtype=np.float32)

    rnn_preprocessor = make_preprocessor(NUMERIC_FEATURES)
    rnn_static_train = rnn_preprocessor.fit_transform(training[FEATURE_COLUMNS])
    if hasattr(rnn_static_train, "toarray"):
        rnn_static_train = rnn_static_train.toarray()
    rnn_static_train = np.asarray(rnn_static_train, dtype=np.float32)

    y_train = np.log1p(training["sales"].to_numpy(dtype=np.float32))
    fnn = train_fnn(fnn_x_train, y_train, args.epochs, args.seed)
    rnn_sequences = build_training_sequences(train, training)
    rnn = train_rnn(
        rnn_sequences,
        rnn_static_train,
        y_train,
        args.epochs,
        args.seed,
    )

    validation = train.loc[train["date"].isin(validation_dates)].copy()
    available_series = validation[KEY_COLUMNS].drop_duplicates()
    total_series_count = len(available_series)
    if len(available_series) > args.max_series:
        available_series = available_series.sample(
            args.max_series, random_state=args.seed
        )
    selected_series = set(
        available_series.itertuples(index=False, name=None)
    )
    validation = validation.loc[
        [
            key in selected_series
            for key in validation[KEY_COLUMNS].itertuples(index=False, name=None)
        ]
    ]

    history = {}
    history_rows = train.loc[train["date"] < validation_start]
    for key, series in history_rows.groupby(KEY_COLUMNS, sort=False)["sales"]:
        if key in selected_series:
            history[key] = series.tail(SEQUENCE_LENGTH).astype(float).tolist()
    missing_history = selected_series.difference(history)
    if missing_history:
        raise SystemExit("Für einige Validierungsreihen fehlen die historischen Lags.")

    results = forecast_validation(
        validation,
        history,
        fnn_preprocessor,
        rnn_preprocessor,
        fnn,
        rnn,
    )
    fnn_rmse = mean_squared_error(results["actual"], results["fnn"]) ** 0.5
    rnn_rmse = mean_squared_error(results["actual"], results["rnn"]) ** 0.5
    print("Validierungszeitraum: {} bis {}".format(
        validation["date"].min().date(), validation["date"].max().date()
    ))
    print(
        "Validierte Store-/Familien-Reihen: {} von {}".format(
            len(selected_series), total_series_count
        )
    )
    print("FNN RMSE: {:.4f}".format(fnn_rmse))
    print("RNN RMSE: {:.4f}".format(rnn_rmse))

    plot_results(
        results, fnn_rmse, rnn_rmse, args.output, show=not args.no_show
    )
    print("Vergleichsgrafik gespeichert: {}".format(args.output.resolve()))

    java_results = load_java_results(args.java_results)
    java_fnn_rmse = mean_squared_error(
        java_results["actual"], java_results["fnn"]
    ) ** 0.5
    java_rnn_rmse = mean_squared_error(
        java_results["actual"], java_results["rnn"]
    ) ** 0.5
    plot_results(
        java_results,
        java_fnn_rmse,
        java_rnn_rmse,
        args.java_output,
        show=not args.no_show,
        rmse_title="Java-Test-RMSE (kleiner ist besser)",
        series_title="Tagesumsatz – Java-Testzeitraum",
    )
    print("Java-Vergleichsgrafik gespeichert: {}".format(args.java_output.resolve()))


if __name__ == "__main__":
    main()
