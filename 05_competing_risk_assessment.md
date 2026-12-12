# Phase 5 — light-touch competing-risk assessment

No competing-risks model was built, and the Phase 4 Cox model was not changed.

## Minimal cancellation check

Among **5,942 identifiable customers**, **2,572 (43.29%)** have at least one cancelled invoice (`InvoiceNo` beginning with `C`). Within the valid-purchase modeling population, the corresponding count is **2,496 of 5,852 (42.65%)**. Among all identifiable customers with a cancellation, **2,125 (82.62%)** make a valid purchase strictly after their first cancellation; even after the last observed cancellation, **1,770 (68.82%)** purchase again.

For a deliberately descriptive stress check, “cancellation-heavy” means the upper decile of cancelled-invoice counts among customers with a cancellation: at least **6 distinct cancelled invoices**. This group contains **308 customers**. **307 (99.68%)** later purchase after their first cancellation, and **220 (71.43%)** purchase after their final cancellation. They generate **9,202 subsequent valid orders**, with a median of **19** per customer. Thus cancellation-heavy customers demonstrably continue purchasing. This whole-window grouping is descriptive—not a pre-cutoff predictor or causal comparison—and favors customers with more transaction opportunity.

Cancelled invoices are transaction returns/cancellations, **not voluntary customer churn**. Consistently, none of the **19,494 cancelled-invoice rows** is classified as a valid purchase, and **19,493** carry negative quantity.

## Cause-label conclusion

No available field supplies defensible, mutually exclusive customer-exit causes. The data contains transaction identifiers, dates, products/descriptions, quantities, prices, customer identifiers, country, and source provenance, but no account-closure status, contract end, departure reason, churn reason, or verified lifecycle state. Consequently, permanent customer loss, temporary dormancy, seasonality, natural purchase-cycle completion, and voluntary exit cannot be distinguished reliably. Treating invoice cancellation as customer exit would directly contradict both the data definition and the observed post-cancellation purchasing. Competing-risk estimation is therefore unsupported: cause-specific incidence would require manufactured labels rather than observed causes. This mirrors the real business problem that behavioral inactivity alone cannot separate genuine churn from a naturally completed or temporarily dormant customer lifecycle.
