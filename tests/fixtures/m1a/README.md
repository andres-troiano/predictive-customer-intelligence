# M1.A synthetic fixtures

Public synthetic CSVs for unit/integration tests. No restricted KKBox records.

| Customer | Intent |
|---|---|
| cust_a | Exact within-file duplicate on first payment; later v2 payment; Population C eligible |
| cust_b | Distinct same-day eligible payments (ambiguous first plan); Population C |
| cust_c | Cancel row alongside payment; registration before first pay; Population C |
| cust_d | Eligible payment with anomalous unix-epoch expiration (still eligible) |
| cust_e | Negative amount quarantined; no eligible payment |
| cust_f | First payment before registration → excluded from Population C |
| cust_g | Registration in coverage; first eligible payment only in v2 |
| cust_h | Membership only; no transactions |
