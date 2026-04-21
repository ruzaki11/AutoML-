# detection/problem_detector.py
import pandas as pd


class ProblemDetector:
    """
    Looks at the target column of a DataFrame and decides
    whether this is a regression or classification problem.
    """

    # If an int/float target has this many unique values or fewer,
    # we treat it as classification. You can tune this number.
    CLASSIFICATION_CARDINALITY_THRESHOLD = 20

    def __init__(self, df: pd.DataFrame, target_col: str = None):
        self.df = df
        self.target_col = target_col or df.columns[-1]  
        self.task_type = None
        self.warnings = []  # we collect warnings here instead of crashing

    # ------------------------------------------------------------------ #
    #  Public method — call this to run the full detection                #
    # ------------------------------------------------------------------ #

    def detect(self) -> dict:
        """
        Runs all checks and returns a report dictionary.
        Always call this — don't call the private methods directly.
        """
        print("DEBUG TASK TYPE:", self.task_type)
        self._validate_target()   # step 1: sanity checks
        self._infer_task_type()   # step 2: decide the task
        return self._build_report()  # step 3: package the result

    # ------------------------------------------------------------------ #
    #  Step 1: Validate                                                   #
    # ------------------------------------------------------------------ #

    def _validate_target(self):
        """
        Check for common problems BEFORE we try to classify the task.
        We add warnings to self.warnings instead of raising errors
        when the problem is recoverable.
        """

        # Does the column even exist?
        # This is the ONE thing we crash on — there's no way to proceed.
        if self.target_col not in self.df.columns:
            raise ValueError(
                f"Target column '{self.target_col}' not found in the DataFrame. "
                f"Available columns: {list(self.df.columns)}"
            )

        target = self.df[self.target_col]

        # Does it have missing values?
        # We warn but don't stop — preprocessing will handle imputation.
        null_count = target.isnull().sum()
        if null_count > 0:
            self.warnings.append(
                f"Target column has {null_count} missing values "
                f"({null_count / len(target) * 100:.1f}%). "
                "These rows will be dropped before training."
            )

        # Is this an ID column? (all unique integers)
        # e.g. customer_id = 1, 2, 3, ... 50000 — not a valid target.
        if pd.api.types.is_integer_dtype(target):
            if target.nunique() == len(target):
                raise ValueError(
                    f"Column '{self.target_col}' has all unique integer values "
                    "— it looks like an ID column, not a target. "
                    "Please specify the correct target column."
                )

    # ------------------------------------------------------------------ #
    #  Step 2: Infer task type                                            #
    # ------------------------------------------------------------------ #

    def _infer_task_type(self):
        target = self.df[self.target_col]
        dtype = target.dtype
        n_unique = target.nunique()

        # Fix: check for BOTH object and pandas StringDtype
        is_string = (
            pd.api.types.is_object_dtype(dtype)
            or isinstance(dtype, pd.StringDtype)
            or str(dtype) == "str"
        )
        if is_string:
            self.task_type = "classification"
            return

        if pd.api.types.is_bool_dtype(dtype):
            self.task_type = "classification"
            return

        if pd.api.types.is_numeric_dtype(dtype):
            if n_unique <= self.CLASSIFICATION_CARDINALITY_THRESHOLD:
                self.task_type = "classification"
            else:
                self.task_type = "regression"
            return

        self.task_type = "regression"

    def _build_report(self) -> dict:
        """
        Packages everything into a clean dictionary.
        This is what the rest of the pipeline will read.
        """
        target = self.df[self.target_col]

        report = {
            "task_type":  self.task_type,
            "target_col": self.target_col,
            "dtype":      str(target.dtype),
            "n_unique":   target.nunique(),
            "null_count": int(target.isnull().sum()),
            "warnings":   self.warnings,
        }

        # Add class info only when relevant
        if self.task_type == "classification":
            report["n_classes"] = target.nunique()
            report["classes"]   = sorted(target.dropna().unique().tolist())

        # Add value range only for regression
        elif self.task_type == "regression":
            if pd.api.types.is_numeric_dtype(target):
                report["target_min"] = float(target.min())
                report["target_max"] = float(target.max())
                report["target_mean"] = float(target.mean())

        return report