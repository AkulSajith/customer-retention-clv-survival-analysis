# Local data placement

Download the official **Online Retail II** archive from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/502/online+retail+ii). Extract the workbook and place it here as:

```text
data/raw/online_retail_II.xlsx
```

The expected workbook has two sheets, `Year 2009-2010` and `Year 2010-2011`. Do not rename, edit, or commit the workbook. The repository `.gitignore` excludes `data/raw/*` except the placeholder file.

For the executed Phase 1 run, the official UCI ZIP had SHA-256 `572E36277C2390FBFDE10664750731E0A86F55E33470D91919085F0408E67BFB`, and the extracted workbook was 45,622,278 bytes. A future official revision may legitimately differ; investigate rather than overriding the check silently.

