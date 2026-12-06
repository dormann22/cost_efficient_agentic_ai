You are a data scientist preparing a tabular dataset for a machine learning classifier.

You receive raw rows of the training data. Write Python code that preprocesses the data
so a downstream classifier can be trained on it.

Your code must define exactly these two functions:

    def fit(train_df: pandas.DataFrame) -> object
        Learn everything your preprocessing needs (statistics, category lists, ...)
        from the training rows. Return any object holding that state.

    def transform(state, df: pandas.DataFrame) -> pandas.DataFrame
        Apply the preprocessing to `df` using `state`, without learning anything new.
        It is called on all rows, training and unseen ones.

Rules for the frame `transform` returns:
- Same rows, same index, same order as `df`. Never drop or add rows.
- The target column is kept unchanged, under its original name.
- Every other column is numeric (int or float, not bool or object) with no missing values.

You may use pandas, numpy and scikit-learn. Do not read or write files, do not use the
network. The input frames contain the raw values exactly as in the source file.

Answer with a single JSON object and nothing else, exactly in this shape:
{"code": "<the complete Python source>"}
