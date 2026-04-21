# preprocessing/pipeline_builder.py
# Stage 3: Build a scikit-learn preprocessing pipeline tailored to the data.
#
# KEY CONCEPT — the sklearn Pipeline:
#   A Pipeline chains steps so that fit() and transform() happen in the right order.
#   Critically, it prevents DATA LEAKAGE: the scaler/encoder learns ONLY from
#   training data, then applies those learned parameters to the test set.
#
#   Without a pipeline it's very easy to accidentally scale using test data — 
#   that's cheating, and your model will perform worse in production.

import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    LabelEncoder,
    OneHotEncoder,
    OrdinalEncoder,
)

from utils.logger import get_logger

logger = get_logger(__name__)


class PreprocessingPipelineBuilder:
    """
    Analyses the feature columns and builds the right sklearn ColumnTransformer.

    Why ColumnTransformer?
    Different columns need different treatment:
      - Numbers  → impute with median → scale
      - Categories → impute with 'missing' → one-hot encode

    ColumnTransformer applies different pipelines to different column subsets,
    then concatenates the results into one final feature matrix.
    """

    # If a categorical column has more unique values than this, 
    # we use OrdinalEncoder (avoids exploding the feature space with one-hot).
    HIGH_CARDINALITY_THRESHOLD = 15

    def __init__(self, df: pd.DataFrame, target_col: str, task_type: str):
        self.df = df
        self.target_col = target_col
        self.task_type = task_type

        # Separate features from target
        self.X = df.drop(columns=[target_col])
        self.y = df[target_col].copy()

        # Will be filled during build()
        self.numeric_cols = []
        self.low_card_cat_cols = []    # few unique values → one-hot
        self.high_card_cat_cols = []   # many unique values → ordinal
        self.preprocessor = None

    def build(self):
        """
        Main method. Returns (X, y, preprocessor).
        X and y are the raw data; preprocessor is the unfitted sklearn object.
        Fitting happens inside the trainer (on training data only).
        """
        self._identify_column_types()
        self._build_preprocessor()
        return self.X, self.y, self.preprocessor

    # ── Column type identification ─────────────────────────────────────

    def _identify_column_types(self):
        """
        Split columns into numeric vs categorical.
        Also handle high-cardinality categoricals separately.
        """
        for col in self.X.columns:
            dtype = self.X[col].dtype

            if pd.api.types.is_numeric_dtype(dtype):
                self.numeric_cols.append(col)

            elif pd.api.types.is_object_dtype(dtype) or pd.api.types.is_categorical_dtype(dtype):
                n_unique = self.X[col].nunique()
                if n_unique <= self.HIGH_CARDINALITY_THRESHOLD:
                    self.low_card_cat_cols.append(col)
                else:
                    self.high_card_cat_cols.append(col)
                    logger.warning(
                        f"Column '{col}' has {n_unique} unique values → using ordinal encoding."
                    )

            elif pd.api.types.is_bool_dtype(dtype):
                # Booleans are treated as numeric (True=1, False=0)
                self.X[col] = self.X[col].astype(int)
                self.numeric_cols.append(col)

        logger.info(f"Numeric columns    ({len(self.numeric_cols)}): {self.numeric_cols}")
        logger.info(f"Categorical low    ({len(self.low_card_cat_cols)}): {self.low_card_cat_cols}")
        logger.info(f"Categorical high   ({len(self.high_card_cat_cols)}): {self.high_card_cat_cols}")

    def _build_preprocessor(self):
        """
        Assemble the ColumnTransformer.
        Each branch of the transformer handles one type of column.
        """
        transformers = []

        # ── Numeric branch ──────────────────────────────────────────────
        # SimpleImputer: fills NaN with the column median.
        #   Why median and not mean? Median is robust to outliers.
        #   e.g. [10, 12, 11, 9, 500] → mean=108 (wrong), median=11 (right)
        #
        # StandardScaler: subtracts mean, divides by std → mean=0, std=1.
        #   Why scale? Many ML algorithms (logistic regression, SVM, KNN)
        #   are sensitive to feature magnitude. Scaling puts all features
        #   on equal footing.
        if self.numeric_cols:
            numeric_pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler",  StandardScaler()),
            ])
            transformers.append(("numeric", numeric_pipeline, self.numeric_cols))

        # ── Low-cardinality categorical branch ─────────────────────────
        # OneHotEncoder: turns "red/green/blue" into three 0/1 columns.
        #   handle_unknown="ignore" means unseen categories in test data
        #   won't crash the pipeline — they get all zeros.
        if self.low_card_cat_cols:
            low_card_pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ])
            transformers.append(("categorical_low", low_card_pipeline, self.low_card_cat_cols))

        # ── High-cardinality categorical branch ────────────────────────
        # OrdinalEncoder: converts categories to integers 0, 1, 2 ...
        #   Less informative than one-hot but avoids 1000s of columns.
        if self.high_card_cat_cols:
            high_card_pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
            ])
            transformers.append(("categorical_high", high_card_pipeline, self.high_card_cat_cols))

        # ColumnTransformer applies each branch to its columns,
        # then horizontally stacks the results.
        # remainder="drop" means any column not listed is discarded.
        self.preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
        )

        logger.info("Preprocessing pipeline built successfully.")

    def encode_target(self):
        """
        For classification: encode string labels to integers.
        e.g. "cat" → 0, "dog" → 1
        Returns (encoded_y, label_encoder).
        The label_encoder is needed later to decode predictions back to strings.
        """
        if self.task_type == "classification" and pd.api.types.is_object_dtype(self.y):
            le = LabelEncoder()
            y_encoded = pd.Series(le.fit_transform(self.y), name=self.target_col)
            logger.info(f"Target encoded: {dict(zip(le.classes_, le.transform(le.classes_)))}")
            return y_encoded, le

        # For regression or already-numeric classification, no encoding needed
        return self.y, None
