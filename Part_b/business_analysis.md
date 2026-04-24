B1. Problem Formulation
(a) Machine Learning Problem Formulation: 
The objective is to determine which promotion should be deployed in each store each month to maximize the number of items sold.

Target Variable: Items sold (sales volume) per store per promotion type per month
Candidate Input Features:
Promotion features: Type (discount / loyalty / BOGO), discount depth, duration, prior redemption rate

Store Features: Location type (urban / suburban / rural), footfall, competitor proximity, store size (sq ft)

Calendar features:
Month, quarter, is_weekend flag, festival flag, seasonality index

Historical features:
Lagged sales (t-1, t-2), rolling 3-month avg sales, past promotion uplift per store

Problem type: This is a supervised regression problem — the target is a continuous numeric quantity (units sold). The output of the model is then used to rank promotion types, making the overall system a recommendation engine built on top of regression.

Justification: Because the goal is to predict a numeric outcome (sales volume) for each store–promotion–month combination and select the promotion yielding the highest predicted value, regression is more appropriate than classification. It preserves the magnitude of differences between promotion types rather than flattening them into categories.

(b) Why Items Sold is Better Than Revenue?

Using total sales revenue can be misleading because revenue depends on:
Product prices
Discount percentage
Premium vs low-cost product mix
Inflation.

A promotion may increase revenue without increasing actual demand.
Using items_sold directly measures customer purchase response and promotion effectiveness.

Broader Principle:

In machine learning, the target variable must align closely with the real business objective.
Choosing the wrong target leads to wrong optimization.

(c) Better Alternative Than One Global Model

Instead of one global model across all 50 stores, use:

Segmented / Hierarchical Models

Examples:

Separate models for urban, semi-urban, rural stores
Regional models
Global model with store-level features + interaction terms
Justification:

Different store types react differently to promotions.

Example:

Urban stores may respond better to Loyalty Points Bonus
Rural stores may respond better to Flat Discount

This improves prediction accuracy.

B2. Data and EDA Strategy
(a) Joining Raw Tables
Raw Tables:
transactions
store_attributes
promotion_details
calendar_table
Join Keys:
store_id → transactions + store_attributes
promotion_id or promotion_type → transactions + promotion_details
transaction_date → transactions + calendar_table
Final Grain:

One row = One Store × One Month

Example:

store_id	month	promotion_type	items_sold
Aggregations:
Sum(items_sold)
Monthly footfall
Avg transaction value
Promotion days count
Weekend count
Festival flag
Previous month sales
Competition density
(b) EDA Before Modelling
1. Promotion Type vs Sales

Chart: Bar chart / boxplot

Look for: Which promotion drives highest volume.

Impact: Helps feature selection and baseline strategy.

2. Monthly Sales Trend

Chart: Line chart

Look for: Seasonality and trend.

Impact: Add month, quarter, lag features.

3. Store Location Analysis

Chart: Grouped bar chart by urban/semi-urban/rural

Look for: Different responses across regions.

Impact: Segmented modelling.

4. Correlation Heatmap

Look for: Relationship among footfall, competition, sales.

Impact: Feature selection, remove multicollinearity.

5. Outlier Detection

Chart: Boxplot / histogram

Look for: Extreme stores or abnormal months.

Impact: Winsorization or cleaning.

(c) 80% Transactions Without Promotion
Problem:

The model may learn that no promotion is normal and fail to learn actual promotion effects.

Risks:
Underestimation of promotion impact
Bias toward no-promotion predictions
Poor recommendation quality
Solutions:
Balanced sampling
Weight promotion rows more heavily
Separate uplift model
Promotion-wise validation split
B3. Model Evaluation and Deployment
(a) Train-Test Split
Correct Method:

Use Time-Based Split

Example:

Train = First 80% months
Test = Most recent 20% months
Why Random Split is Wrong:

Random split leaks future information into training data.

This gives unrealistic performance.

Metrics:
RMSE

Measures larger errors strongly. Useful when large mistakes are costly.

MAE

Average absolute error.

Easy business interpretation:

Model misses by 120 items on average.

MAPE

Percentage error. Useful for comparing small and large stores.

(b) Why Different Recommendations for Same Store

Store 12 gets:

Loyalty Points Bonus in December
Flat Discount in March
Explanation Using Feature Importance / SHAP:

The model uses month, seasonality, historical sales, festivals, customer behavior.

December:
Holiday shopping season
Repeat customers active
Loyalty rewards more effective
March:
Lower demand period
Price-sensitive customers
Discount drives purchases better
Business Communication:

Same store behaves differently in different months because customer demand changes seasonally.

(c) Deployment Process
1. Save Model

Use:

joblib.dump(model, "promotion_model.pkl")

Save:

trained model
preprocessing pipeline
version number
2. Monthly Prediction Process

At the start of every month:

Input latest:

store details
expected footfall
competition
calendar flags
month
each possible promotion

Predict items_sold for each promotion.

Choose highest predicted promotion.

3. Output to Marketing Team
Store	Recommended Promotion	Expected Items Sold
4. Monitoring

Track monthly:

RMSE / MAE
Actual vs predicted sales
Promotion success rate
Drift in customer behavior
5. Retraining Trigger

Retrain if:

Error increases continuously
New promotion introduced
Market changes
Customer behavior shifts
6. Governance

Maintain:

model versioning
prediction logs
retraining schedule
approval workflow