# sklearn takeaways

- **Always use Pipeline**. Without it, leakage via scaling/imputation on the whole dataset is inevitable.
- **Start with a linear baseline**. If ridge can't beat 0, something is wrong with your features or target.
- **Read learning curves**, not just final scores. They tell you whether more data would help.
- **Tree models (RF, GBR) don't need scaling**. Linear models always do.
- **Classification_report > accuracy**. Especially for imbalanced data.
- **OneHotEncoder(handle_unknown="ignore")** is a lifesaver when val/test has categories not seen in train.
