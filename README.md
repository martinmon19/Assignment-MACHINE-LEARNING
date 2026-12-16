# Hotel Booking Cancellation Prediction

- **Course:** Machine Learning [P375], CUNEF Universidad
- **Repository:** https://github.com/martinmon19/Assignment-MACHINE-LEARNING

**Authors**
- Martín Monasterio Álvarez (martin.monasterio@cunef.edu)
- Javier González Dimas (j.gonzalezdimas@cunef.edu)
- Jorge Carro Alcoceba (jorge.carro@cunef.edu)

---

## Executive summary

- **Goal:** predict, when a booking is made, the probability that it will be cancelled, so a hotel
  can ask for a deposit or contact the customer only for high-risk bookings instead of applying the
  same policy to everyone.
- **Data:** 119,390 bookings from two hotels in Portugal (July 2015 – August 2017); 86,621 after
  cleaning, 27.7% cancelled. Variables recorded after the booking are excluded, and `deposit_type`
  is left out as a leakage suspect.
- **Method:** split by arrival date (test May – August 2017, used once); five models compared
  against a reference;
  gradient boosting tuned with GridSearchCV on time-based folds (a Bayesian search with Optuna did
  not give a consistent gain); threshold 0.39 chosen to maximise the expected gain from the costs
  of each error.
- **Result (test):** ROC-AUC 0.827 and PR-AUC 0.673. The model flags 4,691 bookings with a precision
  of 69.5% and catches 53.1% of the cancellations, for an expected gain of ≈ €366,000 in four
  months, a theoretical value; on new bookings only, the realistic reference, about €40,000. Asking
  every customer for a deposit would lose money. The success criterion (section 1.4) is met.
- **Recommendation:** a pilot to measure the real effect of the deposit; then score each new
  booking when it is made, alert on the high-risk ones and send a weekly report to the revenue team;
  retrain the model every quarter.

---

## 1. Business problem

### 1.1 Why cancellations matter

Hotels lose revenue when bookings are cancelled: a room that was blocked for weeks may end up empty,
and last-minute cancellations are hard to resell. In this dataset, about 37% of all bookings
(27.7% after cleaning the data) end in a cancellation or no-show.

This is not unusual. A D-EDGE study of the online bookings of 680 European hotels found an average
cancellation rate of 32.9% in 2014, 41.3% in 2017 and 39.6% in 2018 [1], so our raw rate (two
Portuguese hotels, arrivals 2015–2017) is in line with the industry for the same region and years.
The pattern by channel is also the same: in the D-EDGE study, bookings made on the hotel's own
website were cancelled the least (18.2%) and Booking.com bookings the most (about 50% in 2018); in
our clean data, *Direct* bookings are cancelled 14.8% of the time and *Online TA* bookings 35.5%.
The D-EDGE figures cover online bookings only, while our data also includes offline ones.

The amounts involved are large. In four Portuguese resort hotels, the authors of our dataset
measured losses due to cancellations of more than €1.3, €2.2 and €2.7 million per year between 2013
and 2015 [3]. A hotel room is a perishable product: a night that is not sold cannot be sold later.

### 1.2 How hotels handle them today, and the limits

Hotels usually react with general policies:
- **Overbooking** based on an average cancellation rate. If the estimate is wrong, the hotel either
  has empty rooms or has to relocate guests, with compensation costs and reputational damage. The
  usual compensation for a relocated ("walked") guest is one night at another hotel plus transport
  [7], and the hotel may also lose that customer's future bookings [4].
- **Non-refundable rates and deposits** applied to every customer. They reduce cancellations but
  also discourage bookings from customers who would not have cancelled. Strict policies can reduce
  both the number of bookings and revenue, because non-refundable rates usually need large
  discounts to sell [3, 4].

Customer behaviour makes the problem worse: many travellers book with free cancellation and keep
searching for a better deal, cancelling when they find one ("book and search") [8], a habit
encouraged by the free-cancellation offers of online travel agencies [1].

### 1.3 Previous work on these data

The authors of the dataset have published two cancellation models built with data from Portuguese
hotels:
- **Antonio et al. (2017)** [3]: four resort hotels, accuracy above 90% (AUC 0.94–0.98), evaluated
  with a stratified 70/30 split, which mixes bookings from all periods in training and test.
- **Antonio et al. (2019)** [4]: eight hotels, tested on bookings cancelled or checked out after
  31 August 2017, i.e. a split by time. The results are clearly lower: for one resort hotel, test
  accuracy was 0.84, AUC 0.83 and precision 0.46 (different hotels and features, so the comparison
  is only indicative). The main drivers were lead time, country, booking changes, agent and
  deposit type.

What we do differently:
- **Temporal split** by arrival date (section 3), so the model is always tested on arrivals later
  than the ones it learned from.
- **No variables updated after the booking.** The dataset description says the values were taken
  the day before arrival [5], so columns such as `booking_changes` (one of the main drivers in [4])
  may contain information from after the booking was made. We exclude them (section 3). Public
  tutorials with this dataset also warn that `reservation_status` must be removed because it gives
  the outcome away [6].
- **Metrics that fit the imbalance.** Accuracy is misleading here: always predicting "not cancelled"
  already gives 72.3%. We compare models with ROC-AUC and PR-AUC and choose the decision threshold
  from the costs below.

### 1.4 Our approach and the cost of each error

Current hotel policies treat all bookings the same. Predicting the **probability that each individual booking will be cancelled** would allow targeted actions: adjusting overbooking with real risk,
asking for a deposit only on high-risk bookings, or contacting those customers in advance.

The action we assume is the second one: **for bookings with a high predicted risk, the hotel asks for a deposit or contacts the customer**. We do not use the model for overbooking, because there a
false alarm means relocating a guest who does turn up, which is much more expensive (1.2).

The two possible errors have different costs. Let V be the value of a booking (`adr` × nights),
about €400 on average in the clean data (`03`, section 3b):
- **Missed cancellation (false negative):** nothing is done and the room may stay empty, so the
  hotel loses up to V.
- **False alarm (false positive):** a customer who would have come is asked for a deposit. If they
  book elsewhere, the hotel loses V.

We assume that asking for a deposit halves the chance of cancelling, because prepaid bookings are
cancelled about 50% less often than average [2]. So acting on a booking that would really cancel
saves on average **B ≈ 0.5 × V**. This is probably optimistic: customers who choose to prepay were
already less likely to cancel, so part of that 50% is self-selection rather than the effect of the
deposit. Acting on a booking that would not cancel costs **C = q × V**, where q is the share of
those customers who drop the booking when asked for a deposit. There is no public figure for q, so
we take a pessimistic **q = 0.5**, which gives C ≈ B.

Acting on the bookings flagged by the model pays off only if the gains from the real cancellations
cover the losses from the false alarms:

$$\text{precision} \times B \;\geq\; (1-\text{precision}) \times C \quad\Rightarrow\quad \text{precision} \;\geq\; X = \frac{C}{B+C}$$

This is the same reasoning as the classic overbooking rule, which weighs the cost of walking a guest
against the cost of an empty room [9]. With C ≈ B, **X = 0.5**: at least half of the bookings the
model flags must really be cancelled.

X = 0.5 is only the break-even point: with a precision of exactly 0.5 the gains and the losses
cancel out (for every 100 flagged bookings, 50 × B − 50 × C = 0). So in `06` the threshold is the
one that **maximises the expected gain, TP × B − FP × C**, on the time-based folds, where TP are the
flagged bookings that really cancel and FP the false alarms. Precision ≥ 0.5 is kept as a minimum
(it holds automatically whenever the gain is positive), and the threshold that maximises F2 is
reported as well.

X must be above the base rate (28–30% in the validation folds and about 35% in the test period).
With a lower X, flagging every booking would already be profitable, which brings back the "deposit
for everyone" policy that the model is meant to replace. As a sensitivity check, `06` repeats the
choice of threshold for other values of B and q:

| | q = 0.25 | q = 0.5 | q = 1 |
|---|---|---|---|
| **B = 0.5 × V** | X = 0.33 | **X = 0.50** (main case) | X = 0.67 |
| **B = 0.25 × V** | X = 0.50 | X = 0.67 | X = 0.80 |

**Success criterion.** The model is useful if, on the test set (used only once), it ranks bookings
better than a model without information and, at the threshold chosen on the folds, its precision is
above the break-even X = 0.5, so that acting on the flagged bookings has a positive expected gain,
higher than both simple policies: doing nothing (gain 0) and asking every customer for a deposit.
Section 7 checks it.

**Sources**
1. D-EDGE hotel distribution study (2014–2018), reported by PhocusWire:
   https://www.phocuswire.com/Hotel-distribution-market-share-distribution-analysis and Hotel
   Management: https://www.hotelmanagement.net/tech/study-cancelation-rate-at-40-as-otas-push-free-change-policy
2. D-EDGE, "How to prevent hotel no-show and last-minute cancellations?", Hospitality Net:
   https://www.hospitalitynet.org/news/4124422.html
3. Antonio, N., de Almeida, A. and Nunes, L. (2017). Predicting hotel booking cancellations to
   decrease uncertainty and increase revenue. *Tourism & Management Studies*, 13(2), 25–39.
   https://doi.org/10.18089/tms.2017.13203
4. Antonio, N., de Almeida, A. and Nunes, L. (2019). Big data in hotel revenue management: exploring
   cancellation drivers to gain insights into booking cancellation behavior. *Cornell Hospitality
   Quarterly*, 60(4), 298–319. https://doi.org/10.1177/1938965519851466
5. Antonio, N., de Almeida, A. and Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief*,
   22, 41–49. https://doi.org/10.1016/j.dib.2018.11.126
6. "Predicting hotel booking cancellations using machine learning: step by step guide with real data
   and Python", Hospitality Net:
   https://www.hospitalitynet.org/opinion/4099297/predicting-hotel-booking-cancellations-using-machine-learning-step-by-step-guide-with-real-data-and-python
7. Cloudbeds, "What is an overbooking strategy and does my hotel need one?":
   https://cloudbeds.com/articles/why-an-overbooking-strategy-is-important
8. Schwartz, Z. (2021). Consumers vs. revenue managers? The case of cancellations and no shows.
   *Boston Hospitality Review*:
   https://www.bu.edu/bhr/2021/06/29/consumers-vs-revenue-managers-the-case-of-cancelations-and-no-shows
9. eCornell, "The cheapest and best approach to overbooking":
   https://ecornell-impact.cornell.edu/the-cheapest-and-best-approach-to-overbooking/

## 2. Data

**Source:** Hotel booking demand dataset (`hotels.csv`), published in TidyTuesday:
https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-02-11

**Original article:** Antonio, N., de Almeida, A. and Nunes, L. (2019). *Hotel booking demand datasets*.
Data in Brief, 22, 41–49. https://doi.org/10.1016/j.dib.2018.11.126

The dataset contains 119,390 bookings and 32 columns from two hotels in Portugal (a city hotel and
a resort hotel) with arrivals between July 2015 and August 2017.

| Advantages | Disadvantages |
|---|---|
| Real data from hotel management systems | Only two hotels, both in Portugal: results may not generalise |
| Large sample (119,390 bookings) | Data from 2015–2017, before COVID-19 changed travel behaviour |
| Many variables: dates, stay, guests, channel, price, customer history | No booking ID: exact duplicates cannot be told apart from identical real bookings |
| Public and documented in a peer-reviewed article | Agents and companies are anonymised as numeric codes |
| | Some columns are only known after the outcome (data leakage, see below) |

**How to get the data:** download `hotels.csv` from the link above and place it in `data/`.
The `data/` folder is empty in this repository on purpose.

## 3. Problem formulation

- **Type of problem:** supervised learning, **binary classification**.
- **Target:** `is_canceled` (1 = cancelled or no-show, 0 = checked out).
- **Features:** 23 columns known at booking time, although some of them (guests, nights, meal, country, `adr` and special requests) may be updated before arrival, because the data were extracted the day before arrival [5]: `hotel`, `lead_time`, `arrival_date_month`, `arrival_date_day_of_month`, `stays_in_weekend_nights`, `stays_in_week_nights`, `adults`,
  `children`, `babies`, `meal`, `country`, `market_segment`, `distribution_channel`,
  `is_repeated_guest`, `previous_cancellations`, `previous_bookings_not_canceled`,
  `reserved_room_type`, `deposit_type`, `agent`, `company`, `customer_type`, `adr` and
  `total_of_special_requests`. Each booking is described by these 23 features, and the model
  estimates the probability that it is cancelled, P(is_canceled = 1 | features).
- **Excluded features:**
  - *Leakage, outcome:* `reservation_status` matches the target exactly (*Canceled* and *No-Show* → 1,
    *Check-Out* → 0) and `reservation_status_date` is the date of that final status. Using them would
    give a perfect but useless model.
  - *Leakage, recorded after the booking:* `assigned_room_type` (decided by the hotel, often at
    check-in), `required_car_parking_spaces` (none of the 7,290 bookings that asked for parking was
    cancelled), `booking_changes` (counted until check-in or cancellation) and `days_in_waiting_list`
    (fixed once the booking is confirmed).
  - *Other reasons:* `arrival_date_year` (a model is applied to future years) and
    `arrival_date_week_number` (repeats the month).
- **Leakage suspect:** `deposit_type` stays among the 23 candidates, but "Non Refund" bookings are
  cancelled far too often to be real customer behaviour (section 5). According to the dataset
  documentation [5], it is calculated from the payments recorded for the booking before its arrival
  or cancellation date, so it can include payments made after the booking, up to the cancellation.
  The main model is trained without it, and `05_models` compares models with and without it.
- **Model inputs:** `04_preprocessing` turns the 23 candidates into **21 model inputs**: `children`
  and `babies` are merged into `has_children`; `previous_cancellations`,
  `previous_bookings_not_canceled` and `company` become yes/no variables (`has_previous_cancellations`,
  `has_previous_bookings`, `has_company`); and `deposit_type` is kept aside (leakage suspect, above).
  After one-hot encoding the categorical columns, the model sees 78 columns.
- **Class balance:** 27.7% of the 86,621 clean bookings are cancelled and 72.3% are not. Always
  predicting "not cancelled" already gives 72.3% accuracy, so models are evaluated with ROC-AUC,
  PR-AUC, precision and recall rather than accuracy.
- **Validation:** the data are split **by arrival date**, not at random: train July 2015 – December
  2016, validation January – April 2017 and test May – August 2017 (`04_preprocessing`). The model is
  always evaluated on arrivals later than the ones it learned from. A later arrival is not always a
  booking made later: 65.3% of the test bookings were made before May 2017, and `06` measures how
  this affects the result (section 5). Hyperparameters
  and the threshold are chosen with time-based folds inside train + validation (`06`), and the test
  set is used only once. The cancellation rate rises from one period to the next, and `06` reports
  how this affects the results.

## 4. Project structure

```
README.md
requirements.txt               ← libraries and versions
data/                          ← empty; place hotels.csv here
notebooks/
    01_cleaning.ipynb          ← data types, missing values, duplicates, erroneous values
    02_outliers.ipynb          ← detection and treatment of extreme values
    03_distributions.ipynb     ← distributions and relationship with cancellation
    04_preprocessing.ipynb     ← temporal split, feature transformations, unfitted preprocessor
    05_models.ipynb            ← model comparison, feedback comparisons, candidates for 06
    06_tuning_evaluation.ipynb ← time-based folds, tuning, threshold, final test evaluation
    07_interpretability.ipynb  ← SHAP: what drives the predictions, leakage checks, actions
```

**How to run:** install the libraries with `pip install -r requirements.txt` and run the notebooks
in order. `01_cleaning` creates `data/hotels_clean.csv`, which is used by the other notebooks, and
`data/hotels_clean_with_duplicates.csv` (the same cleaning, keeping the duplicates, for the
comparison in `05`). `02_outliers` creates `data/hotels_outliers.csv` (the same data with the
`doubtful` column). `04_preprocessing` creates `data/train.csv`, `data/val.csv`, `data/test.csv`,
`data/preprocessor.joblib` and `data/feature_columns.joblib`, which are used by the modelling
notebooks, and `data/train_dup.csv`, `data/val_dup.csv` and `data/test_dup.csv` (the same sets
keeping the duplicates, for the comparison in `05`). `06_tuning_evaluation` saves the final model
in `data/final_model.joblib`. `07_interpretability` only reads the files of `04` and saves nothing.

## 5. Key findings and actions

**Data cleaning (`01_cleaning`)**
- 31,994 exact duplicates (26.8%) removed in the main version. There is no booking ID, so an exact
  duplicate may be a repeated record or a real second booking with the same values; they
  concentrate in *Groups*, *Offline TA/TO* and *Corporate*, where several identical rooms are
  common. They are cancelled far more often (63.1% vs 27.5%), so if they are repeated records,
  keeping them would count the same booking several times and inflate the cancellation rate
  (37.0% with them, 27.5% without). With a split by arrival date, identical rows always fall in the
  same set, so they are not a train/test leakage problem. `01_cleaning` also saves a version that
  keeps them (`hotels_clean_with_duplicates.csv`, 118,547 bookings, 37.3% cancelled), and `05`
  compares both versions on the same validation rows.
- Missing values filled: `children` (0), `country` (*Unknown*), `agent` (*No agent*), `company` (*No company*).
- Erroneous bookings removed: negative rate, one rate of 5,400 (a data entry error), 0-night stays, bookings with no guests and extreme guest counts.
- Final dataset: 86,621 bookings.

**Outliers (`02_outliers`)**
- Extreme values in `adr`, `lead_time` and total nights detected with the 1.5 × IQR rule, with
  limits computed **per hotel** because their distributions differ (e.g. 7-night stays are 17% of
  resort bookings but 3.5% of city bookings).
- 6,441 bookings (7.4%) flagged. They are rare but plausible (groups booking far in advance, long holiday stays, free stays) and are kept; the only clear error, a rate of 5,400, was already removed in `01_cleaning`.
- Flagged bookings are cancelled more often (40.5% vs 26.6%), especially long stays and long lead
  times, so extreme values carry useful information for the model.
- 95% confidence intervals confirm that these differences are unlikely to be due to chance
  (e.g. 39.3%–41.7% for flagged bookings vs 26.3%–27.0% for the rest). The 344 bookings marked
  as doubtful are saved in `data/hotels_outliers.csv` for the modelling notebooks.

**Distributions (`03_distributions`)**
- Cancellation rate rises with **lead time**: 8.5% for bookings made a week or less ahead vs 39.8% for
  more than six months (+31.3 points, 95% CI [30.3, 32.2]). It also rises with **price** (15.6% below
  50 per night vs 37.6% above 200).
- **Customer history** separates the classes strongly: customers who cancelled before cancel again
  68.2% of the time vs 26.9% for the rest (+41.3 points, [39.0, 43.5]), while repeated guests (8.2% vs
  28.4%, −20.2 points, [−21.2, −19.2]) and customers with previous stays (5.0%) rarely cancel.
- Individual online bookings cancel the most (*Online TA* 35.5% vs *Direct* 14.8%, +20.7 points,
  [20.0, 21.5]); bookings with an agreement cancel much less (*Corporate* 12.2%, *Group* 7.6%). The City
  Hotel cancels more than the Resort Hotel (30.2% vs 23.7%, +6.5 points, [5.9, 7.1]), and cancellations
  peak in summer. With 86,621 bookings, every one of these intervals is far from 0.
- **Strength of the associations (Cramér's V):** every categorical variable has a weak to moderate
  association with cancellation (0.06–0.30), so no single one decides it. The strongest are `agent`
  (0.27 grouped into top 10 + "Other") and `market_segment` (0.22); `hotel` and `meal` are the weakest
  (0.07 and 0.06). `market_segment` and `distribution_channel` overlap strongly (V = 0.72).
- *Non Refund* deposits are cancelled 94.7% of the time, and the market segment does not explain it:
  inside every segment they cancel far more than *No Deposit* bookings (*Groups* 95.9% vs 16.7%,
  *Offline TA/TO* 99.0% vs 13.1%), and all 858 *Transient* "Non Refund" bookings were cancelled. A
  customer who has paid a non-refundable deposit has the most reason not to cancel. The dataset
  documentation [5] explains it: the value is calculated from the payments recorded for the booking
  before its arrival or cancellation date, so it can include payments made up to the cancellation.
  `deposit_type` is treated as a **leakage suspect**.
- **Leakage check:** besides `reservation_status` and its date, four columns are recorded or updated
  after the booking is made and are excluded: `assigned_room_type`, `required_car_parking_spaces`
  (0% cancellations), `booking_changes` and `days_in_waiting_list`. 23 candidate features remain.
- Actions: mostly-zero counts turned into yes/no variables, rare categories grouped into "Other"
  (top 10 countries and agents), "Undefined" merged into "SC" in `meal`.

**Preprocessing (`04_preprocessing`)**
- **Temporal split by arrival date**, not at random, so the model is always evaluated on arrivals
  later than the ones it learned from: train July 2015 – December 2016 (55,092
  bookings, 25.2% cancelled), validation January – April 2017 (13,849, 28.6%) and test May – August
  2017 (17,680, 34.8%). The cancellation rate rises over time, so the model always faces a
  slightly different future. The test set is used only once, at the end of `06`.
- **Fixed transformations** decided in the EDA, applied before the split because they learn nothing
  from the data: yes/no variables for counts that are almost always 0 (`has_children`,
  `has_previous_cancellations`, `has_previous_bookings`, `has_company`), caps on the rare high
  counts (5 or more weekend or week nights → 5, 4 or more adults → 4, 3 or more special requests →
  3) and *Undefined* merged into *SC* in `meal`.
- **Learned from train only**, so that validation and test play the role of the future: top 10
  countries and agents (the rest → *Other*), categories with fewer than 50 bookings → *Other*, and
  the lower `adr` limit of `doubtful` (9.65). Folds A and B of `06` fall inside train, so in those
  two folds the groupings have already seen the months being predicted. The lists barely change
  when they are learned per fold (the same top 10 agents, one country swapped in fold B, about 5% of
  its bookings), and retraining the final model of `06` with them gives the same PR-AUC in fold A
  (0.6668) and 0.6720 instead of 0.6698 in fold B (`04`, section 6.1), so they are kept as they are.
- **Unfitted preprocessor**: `StandardScaler` for the 7 numeric features, `OneHotEncoder` with
  `handle_unknown="ignore"` for the 9 categorical ones and the 5 binary ones as they are (21
  features, 78 columns after encoding). It is fitted inside a `Pipeline` with the model, on train
  only and inside each fold. `deposit_type` (leakage suspect) and `doubtful` are kept out of the
  lists so that `05` can test them.
- **No log transforms or ratios.** The final model is gradient boosting, which splits each feature
  at thresholds, so a log or any other transformation that keeps the order of the values does not
  change it. The scaler is only needed by logistic regression and SVM in `05`.
- **Version with duplicates** built with exactly the same steps and the same category lists, and
  checked row by row: once its duplicates are removed it gives the same rows as the main version, so
  the only difference between both versions in `05` is the duplicated rows.

**Models (`05_models`)**
- Models are compared on the validation set (January–April 2017, 13,849 bookings) with ROC-AUC and
  PR-AUC; the test set is not used. The reference, which always predicts "not cancelled", gets 71.4%
  accuracy, ROC-AUC 0.5 and PR-AUC 0.286 (the share of cancellations): the minimum to beat.
- Five models were trained, each without and with `class_weight="balanced"`: logistic regression,
  decision tree, random forest, gradient boosting and SVM (trained on a sample of 10,000 rows
  because it is too slow with 55,092, so its comparison is not completely fair).
- **Gradient boosting is the best** (ROC-AUC 0.849, PR-AUC 0.669), followed by **random forest**
  (0.843, 0.657). The logistic regression (0.811, 0.603), the decision tree (0.824, 0.589) and
  the SVM (0.795, 0.596) are clearly behind.
- **Class weights** do not clearly improve the models: the PR-AUC is lower in gradient boosting
  (0.669 to 0.663) and in random forest (0.657 to 0.651), and the ROC-AUC is mixed. They mostly
  move the threshold, which is chosen in `06`, so the candidates are used without weights.
- **`deposit_type`**: adding it improves both models a little (PR-AUC 0.669 to 0.681 in gradient
  boosting and 0.657 to 0.669 in random forest), but it is a leakage suspect (calculated from the
  payments recorded up to the cancellation), so the main model stays without it.
- **`market_segment` and `distribution_channel`**: removing either one lowers the scores a little
  in both models (ROC-AUC by at most 0.002, PR-AUC by up to 0.01). They overlap, but tree models are
  not affected by it, so both are kept. **`doubtful`** does not clearly help and is not used.
- **Duplicates**: trained with and without them and scored on the same validation rows, the
  differences are very small (gradient boosting PR-AUC 0.676 with duplicates vs 0.669 without;
  random forest 0.660 vs 0.657), within the noise. The version without duplicates stays as the main
  one because the copies cannot be told apart from real bookings (no booking ID), and keeping them
  would raise the cancellation rate of train from 25.2% to 36.4%, far from the 28.6% of validation,
  which would shift the probabilities and the threshold.
- **Output for `06`**: gradient boosting and random forest (no class weights, 21 variables, without
  `deposit_type` and `doubtful`), with the logistic regression as the reference. Their
  hyperparameters are tuned in `06` with the time-based folds.

**Tuning and evaluation (`06_tuning_evaluation`)**
- **Time-based folds A–C** inside train + validation: each fold trains on the past and predicts the
  next block (July–September 2016, October–December 2016, January–April 2017), and they are passed
  to `GridSearchCV` with `cv=`. The test set is loaded only in the last section and used once.
- **Reference**: logistic regression, mean PR-AUC 0.611. Its probabilities are too low (it predicts
  15–23% while 28.5–29.9% were cancelled), because each fold trains on older bookings with fewer
  cancellations. This is why the threshold is chosen on the folds and not fixed at 0.5.
- **Candidates**: before tuning, random forest is slightly ahead of gradient boosting on the folds
  (mean PR-AUC 0.660 vs 0.651), the opposite of the single validation split in `05`. After tuning
  both reach about 0.666–0.667. **Final model: gradient boosting** (`learning_rate=0.05`,
  `max_leaf_nodes=15`, `min_samples_leaf=20`): PR-AUC 0.6664, practically the same as the best
  (0.6666), the highest ROC-AUC (0.836) and the most stable across folds (standard deviation
  0.003). The best settings are simpler than the defaults (trees of 15 leaves instead of 31).
- **Bayesian search (Optuna)**: 40 trials with `TPESampler(seed=42)` on the same folds, with
  continuous ranges for `learning_rate`, `max_leaf_nodes`, `min_samples_leaf` and
  `l2_regularization`. The best trial (10 leaves, 189 bookings per leaf) raises the mean PR-AUC on
  the folds from 0.6664 to 0.6753, but it was chosen as the best of 40 on these same folds and most
  of the gain comes from fold A (+0.022); in folds B and C, the closest in time to the test period,
  it is only +0.002 and +0.003, and the model is less stable (standard deviation 0.010 vs 0.003).
  Optuna is kept as an experiment: the grid model and the threshold of 0.39 do not change, so the
  test set is still used only once.
- **Threshold 0.39**, the one with the highest expected gain TP × B − FP × C (B = C = 0.5V; 0.40
  gives the same gain, and 0.39 catches more cancellations). On the folds it flags 7,289 bookings
  with a precision of 70.3% and a recall of 48.4%, for a gain of 1,478.5 V, against 1,021 V for the
  logistic regression. Bookings scored between 0.3 and 0.4 are really cancelled 48.1% of the time,
  so the threshold sits where the real risk crosses 50%. The threshold compensates for the low
  probabilities in the decision (which bookings are flagged), but it does not calibrate them.
- **Sensitivity to the costs**: the threshold depends only on X = C/(B + C): 0.24 for X = 0.33,
  0.39 for X = 0.5, 0.45 for X = 0.67 and 0.79 for X = 0.80, where the model flags very few
  bookings (364).
- **Test (May–August 2017, evaluated once)**: ROC-AUC 0.827 and PR-AUC 0.673, close to the folds.
  At 0.39 the model flags 4,691 bookings: 69.5% of them are cancelled, and it catches 53.1% of all
  cancellations (3,261 of 6,147). The expected gain is 915.5 V (≈ €366,000 at V ≈ €400 in four
  months), while asking every customer for a deposit would lose 2,693 V. The model predicts 28.4%
  on average while 34.8% were cancelled; in hindsight the best test threshold was 0.36 (948 V),
  only about 3.5% more.
- **Temporal diagnostic**: the split is by arrival date, so 65.3% of the test bookings were made
  before 1 May 2017 and 55.9% of the test cancellations had already happened by then; in real use
  the hotel would already know about them. With the same model and threshold, on the 6,137 bookings
  made from 1 May (short lead times only, since they arrive by August) the precision is 63.6% and the
  expected gain 99.5 V (≈ €40,000); without the cancellations already made before 1 May, the
  precision falls to 43.1%, below the break-even of 0.5, and the gain is −174 V. The folds have the
  same issue (52.8%, 46.6% and 32.2% of their cancellations happened before each block started), so
  the threshold was also chosen on a population that includes them. The €366,000 are therefore a
  theoretical value, if every booking is scored when it is made; about €40,000 in four months on new
  bookings is the realistic reference.

**Interpretability (`07_interpretability`)**
- We explain the final configuration of `06` with **SHAP**, trained on train only and explained on
  the validation set (ROC-AUC 0.851, PR-AUC 0.663). The model evaluated on test was retrained on
  train + validation, so it has already seen those bookings and is not used here.
- **Main drivers**: bookings from Portugal (*country_PRT*), agent 9, special requests and lead time
  weigh more than twice as much as any other feature. Agent 9 has 31% of the bookings in train and
  37% in validation, all from online travel agents for the City Hotel in validation, and cancels
  37.2% and 44.5% against about 20% for the rest. Customers who cancelled before get the strongest
  push of the model (up to +3.5 in log-odds), and those who stayed before without cancelling the
  opposite one. These are the same drivers as in the EDA.
- **How they act**: last-minute bookings are pushed strongly towards "not cancelled" and the risk
  grows after about 15–20 days of lead time; the big change in special requests is between 0 and 1
  (asking for anything matters more than how many things); a higher price adds a little risk, but
  its effect is small.
- **Individual bookings**: the highest-risk booking (93.6%, really cancelled) comes from agent 9,
  is a stay of 10 nights or more and has no special requests; it is not from Portugal. No single
  feature decides a prediction: each one is the sum of many pushes.
- **Leakage checks.** Of the variables kept "with caution" in `03`, only the country and special
  requests are among the main drivers, so both were checked, together with agent 9:
  - Country: Portugal cancels 35.6% vs 19.5% for the rest in train, but 30.1% vs 28.0% in
    validation. If the country leaked the outcome, the gap would be large in every period. Without
    the country the PR-AUC falls from 0.663 to 0.617, so it stays, but its effect changes over time.
  - Special requests: bookings with at least one request cancel less (18.7% vs 31.0% in train,
    23.6% vs 33.5% in validation), but far from the 0% of parking in `03`, and the gap is stable.
    Without them the PR-AUC falls from 0.663 to 0.623, so they stay.
  - Agent 9: it cancels 37.2% in train and 44.5% in validation, against about 20% for the rest. A
    value recorded at the cancellation would push it close to 100%, as with *Non Refund* deposits;
    it looks like the real behaviour of a large online intermediary.
  - We see no sign of leakage, but it cannot be fully ruled out, because we do not know when the
    hotels record these values.
- **Actions for the hotels**: ask for a deposit or offer a non-refundable rate to customers who
  cancelled before; loyalty perks for those who stayed without cancelling; contact before arrival
  for long lead times or long stays with no special requests; review the cancellation terms with
  agent 9, online travel agents and group blocks; retrain the model every quarter. SHAP shows
  signals, not causes, so the actions should first be tested in a pilot. The country is a signal of
  the model, not a criterion for the hotels: we do not propose treating customers differently by
  nationality.

## 6. Limitations

- **The probabilities are not calibrated.** The model underestimates the risk: in test it predicts
  28.4% on average, while 34.8% were cancelled. Its probabilities rank bookings well, but they
  cannot be read as real percentages. The threshold chosen on the folds compensates for this in the
  decision, but it does not calibrate them.
- **Expected gain, not proven savings.** Both the €366,000 and the ≈ €40,000 come from our cost
  assumptions (B = C = 0.5V, section 1.4). The data show that cancellations can be predicted, not that asking for a deposit
  prevents them, nor how many customers would leave when asked (q). A pilot on a random sample of
  bookings is needed to measure both.
- **The model is only valid when the booking is made.** Scoring on 1 May all the test bookings
  still active (the new ones plus older ones that had not cancelled yet) gives a precision of 43.1%,
  below the break-even of 0.5, and a gain of −174 V (temporal diagnostic, section 5). The older
  bookings had already gone months without cancelling, which the model cannot see. So each booking
  must be scored when it is made, not later in batches.
- **Half of the cancellations are missed.** At 0.39 the recall in test is 53.1%. This is a choice:
  the model acts where it is most confident, and a lower threshold would catch more cancellations
  but also more false alarms, which cost money. The missed ones are handled as today.
- **The cancellation rate rises over time** (25.2% → 28.6% → 34.8%), and some effects change
  between 2016 and 2017 (Portugal, agent 9), so the model and its threshold have to be retrained
  regularly with recent bookings.
- **Leakage cannot be fully ruled out.** We do not know when the hotels record the country, the
  special requests or the deposit type. The checks show no sign of leakage for the first two, and
  `deposit_type` is left out as a suspect, but this cannot be confirmed without the hotels'
  systems.
- **The €366,000 are a theoretical value.** The split is by arrival date, so the test includes
  bookings made, and cancellations already known, before May 2017 (temporal diagnostic, section 5).
  On the new bookings, the ones the model could really act on, the expected gain is about €40,000 in
  four months, a lower bound because they only include short lead times. A split by booking date
  (arrival date − `lead_time`), with folds that leave out the cancellations already known at each
  cut-off, would follow real use more closely and could move the threshold.
- **Only two hotels in Portugal, 2015–2017.** The drivers (agent 9, Portugal) are specific to them
  and may not hold for other hotels, or after COVID-19 changed travel behaviour.
- **No booking ID.** Exact duplicates cannot be told apart from real identical bookings (e.g.
  groups). The main version leaves them out; keeping them barely changes the results (`05`), but it
  raises the train cancellation rate from 25.2% to 36.4%.
- **Metric note.** PR-AUC is computed as average precision (`average_precision_score`). A random
  model would score the share of cancellations, which differs between periods (about 0.29 in the
  folds, 0.35 in test), so PR-AUC values are best compared within the same period.

## 7. Conclusions

- **The success criterion (section 1.4) is met.** On the test set the precision at 0.39 is 69.5%,
  above the break-even of 0.5, and the expected gain (915.5 V) beats doing nothing (0) and asking
  every customer for a deposit (−2,693 V). On the new bookings only, the precision is 63.6%, still
  above 0.5. This holds when each booking is scored as it is made; scoring older bookings later,
  once they have gone months without cancelling, would lose money (section 6).
- **Cancellations can be predicted** with information available when the booking is made (with
  the caveats above): on bookings it had never seen (May–August 2017), the final gradient boosting
  ranks bookings by risk with a ROC-AUC of 0.827 and a PR-AUC of 0.673, against 0.5 and 0.35 for a
  model without information.
- **A targeted policy beats a general one.** Asking for a deposit only on the bookings above the
  0.39 threshold has an expected gain of 915.5 V in four months (≈ €366,000) if every booking is
  scored when it is made. This is a theoretical value: on the new bookings only, the realistic
  reference, the gain is still positive, about €40,000 (precision 63.6%). Asking every customer
  would lose 2,693 V. The value depends on the costs: if a false alarm costs much more
  than a caught cancellation saves (X = 0.80), the model is barely worth using.
- **The drivers are consistent** between the EDA and SHAP: lead time, customer history, special
  requests, the channel (agent 9, online travel agents) and the country.
- **The evaluation respects time**: split by date, time-based folds, the test set used once,
  variables recorded after the booking excluded, and the threshold chosen from the costs, never
  from the test set.
- **Recommendations**: run a pilot on a random sample of bookings to measure the effect of the
  deposit and the share of customers lost (q); then score each new booking when it is made, with an
  alert for the high-risk ones and a weekly report to the revenue team, with the threshold re-chosen from the measured costs on folds built
  like real use; retrain it every quarter with recent bookings; and
  use the country only as a signal of the model, never as a criterion to treat customers
  differently.

## 8. Changes after the first-assignment feedback

| # | Feedback | What we did | Where |
|---|---|---|---|
| 1 | External evidence, prior work on the dataset and the cost of each error | Industry cancellation rates and losses, previous models on these data, costs B and C and the break-even precision | README, section 1 |
| 2 | Test the removal of duplicates instead of only justifying it | A version that keeps them, prepared with the same steps and compared on the same validation rows: the differences are very small, and the main version stays without them | `01_cleaning`, `04_preprocessing` (section 8), `05_models` |
| 3 | Re-examine `deposit_type` | Checked inside each market segment, explained with the dataset documentation and compared with and without it in the models; the main model stays without it | `03_distributions`, `05_models`, README sections 3 and 5 |
| 4 | Association measures, tests or intervals for the rate differences, and save `doubtful` | Cramér's V, 95% confidence intervals for the differences in cancellation rate, `doubtful` saved and tested as a feature | `02_outliers`, `03_distributions`, `05_models` |
| 5 | Temporal validation and soften "known at booking time" | Split by arrival date, time-based folds, the test set used once, and a temporal diagnostic; the features are described as possibly updated before arrival | `04_preprocessing`, `06_tuning_evaluation`, README section 3 |
| 6 | Empty `data/` folder and `requirements.txt` | `data/` is empty in the repository and the libraries are listed in `requirements.txt` | Repository root |
