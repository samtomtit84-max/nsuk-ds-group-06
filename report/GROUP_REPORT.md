# Farm practices associated with yam yield in Nasarawa State: a reproducible data science analysis

**Group 06** · NSUK Python for Data Science Workshop 2026 · Group project

**Authors:** *Olajimbiti Praise Iyanuoluwa, TITUS SAMUEL TOMMY , Ali David Gaga ,  Kwembe Prince Aondover, Name 5*

> *How to use this template: replace every line in italics with your own writing, then delete the guidance. Each
> section lists who usually drafts it, but agree this in your group. Target length: **1,500–2,500 words**, plus figures
> and tables. Every number must come from your notebook. To include a figure:*
> `![Figure 1: caption](../figures/fig1_yield_by_seed_and_staking.png)`

---

## Abstract *(Member 5, written last, ~150 words)*
This study examined the factors influencing yam yield among farms across Nasarawa State, Nigeria. The analysis used a synthetic survey dataset initially containing 2,436 farm records across 13 Local Government Areas (LGAs). Following data cleaning and preprocessing, 2,360 farm records were retained for analysis. Statistical methods included descriptive analysis, Welch's t-tests, chi-square tests, and multiple regression, alongside machine learning models for yield prediction. Results showed that farms practising staking achieved a significantly higher mean yield (10.46 t/ha) than non-staked farms (8.83 t/ha), representing a difference of 1.63 t/ha (p < 0.001). The chi-square test also revealed a significant association between cooperative membership and access to credit (χ² = 205.63, p < 0.001). Multiple regression achieved an adjusted R² of 0.599, while linear regression was the best-performing machine learning model, with a test R² of 0.586 and MAE of 1.42 t/ha. Overall, farm practices and socioeconomic factors were important predictors of yam yield.

## 1. Introduction and research question *(Member 5 or Coordinator)*
Yam is an important food and cash crop in Nigeria, contributing to household food security, employment and income generation for farmers. In Nasarawa State, smallholder yam farming provides an important agricultural livelihood for many rural households. However, yam yield may vary depending on farming practices, access to agricultural resources and farmers' socioeconomic characteristics. Understanding the factors associated with higher yam yield can help identify areas for improving agricultural productivity and supporting farmers' livelihoods.

This study investigates the factors associated with yam yield among smallholder farmers in Nasarawa State. The main research question is:

RQ: Which farm practices are associated with higher yam yield among smallholder farmers in Nasarawa State?

The study tests the following three hypotheses:
- H1: Farms that stake their yam vines have a higher mean yield than farms that do not.
- H2: Cooperative members are more likely to have access to credit.
- H3: Mean yield differs between male and female farmers.
The analysis uses a synthetic dataset designed to imitate a yam farm survey across the 13 Local Government Areas (LGAs) of Nasarawa State. The data were simulated specifically for teaching and practical learning purposes. They do not represent actual survey responses from farmers and should not be interpreted as evidence of real agricultural conditions in the state.

## 2. Data and cleaning *(Member 1)*
### 2.1 The dataset
The study used a synthetic yam farming survey dataset designed to represent smallholder yam farmers across 13 Local Government Areas (LGAs) in Nasarawa State, Nigeria. The original dataset contained 2,436 rows and 28 columns. Each row represents one yam farm or farm-level survey record, identified by a unique farm identification number (farm_id).

The main outcome variable is yield_t_per_ha, which measures yam yield in tonnes per hectare (t/ha). This variable was selected to assess differences in farm productivity and identify factors associated with higher yam yields.

The dataset contains four main groups of variables:
1. Farmer characteristics: Age, gender, education level, household size and years of farming experience.
2. Farming practices: Seed source, sett weight, mound density, planting month, staking, fertilizer application, organic manure, intercropping and weeding frequency.
3. Environmental and resource factors: Soil type, rainfall, pest and disease levels, extension visits, cooperative membership, access to credit and distance to market.
4. Farm outcomes: Number of tubers harvested per hectare, harvest revenue in Nigerian naira and yam yield in tonnes per hectare.
The dataset was created using simulated data for educational and practical data science training. Therefore, it does not represent actual field survey observations and should not be used to make claims about real yam farmers in Nasarawa State.
### 2.2 Data-quality problems and how we fixed them
The initial data audit identified several quality problems that could affect the accuracy and reliability of the analysis. These included duplicate records, inconsistent category labels, incorrect data types, missing values, invalid numerical entries and variables that could cause data leakage during machine learning.

The following table summarises the problems identified in Part 1.9 of the notebook and the corrective actions taken.
| Problem | Columns | Rows affected | Fix |
|---|---|---|---|
|Duplicate rows |All columns |36 |Removed duplicate records using drop_duplicates(). |
|Inconsistent spelling and spaces |lga |351	 |Removed extra spaces, standardised spelling and mapped names to the 13 official LGAs |
|Yes/No written in different ways |Five Yes/No columns |1,184 non-standard entries across columns |Standardised variations such as YES, yes, Y and N into Yes/No. |
|Male/Female written in different ways	 |gender |241	 |Standardised M, F, male and female into Male/Female. |
|Month written in different ways |planting_month |568 non-standard entries |Standardised abbreviations, lowercase names and numeric month codes into full month names. |
|Numbers stored as text |fertilizer_kg_per_ha, harvest_revenue_naira |108 fertiliser entries; 612 revenue entries requiring conversion |Removed currency symbols and commas where necessary and converted columns to numeric format. |
|Missing-value code |rainfall_mm |28 |Replaced -999 with NaN. |
|impossible values |farmer_age, farm_size_ha, mound_density_per_ha, yield_t_per_ha |15 age; 9 farm size; 7 mound density; 4 yield |Applied valid ranges and converted invalid values to NaN. |
|missing values |Multiple columns |794 missing cells across nine columns |Retained missing values for subsequent model-pipeline imputation. |
|Data leakage |harvest_revenue_naira, tubers_harvested_per_ha |2 columns |Excluded both variables from machine learning predictor features. |


Note: The category counts represent non-standard entries across columns, not necessarily unique farms. Missing-value counts represent missing cells, not unique affected farms.

Final dataset after cleaning
After applying the cleaning procedures, the dataset was reduced from 2,436 rows and 28 columns to 2,360 rows and 28 columns. This means that 76 records were removed, primarily through duplicate removal and the exclusion of records without valid yield values.

Missing values were deliberately not filled during the initial cleaning stage. This decision was made to prevent data leakage during machine learning. Filling missing values before splitting the dataset could allow information from the test data to influence the training process, resulting in overly optimistic model performance. Instead, missing numerical and categorical values were handled later within the machine learning preprocessing pipeline, which learns imputation values from the training data only.

Consequently, the cleaned dataset retained its remaining missing values for appropriate handling during subsequent statistical analysis and model development.


### 2.3 Leaky variables
Two columns were excluded from the machine learning prediction features because they contain information that is only available after harvesting. These are:

1. harvest_revenue_naira: This represents the money earned from selling the harvested yam. It is calculated using yield, farm size and selling price. Including it would give the model access to information directly related to the outcome it is supposed to predict.

2. tubers_harvested_per_ha: This measures the number of yam tubers harvested per hectare. Since this information is only available after digging up the yam, it cannot be used by a farmer seeking to predict yield before harvest.

Including these variables would cause data leakage, allowing the model to use future information that would not realistically be available at prediction time. This could produce artificially high accuracy and misleading results.

Therefore, both variables were excluded from the prediction features to ensure that the machine learning models used only information available before harvest. The notebook demonstrates this problem by showing that including the number of tubers harvested increases the model's R² to approximately 0.87, compared with approximately 0.62 without the leaky feature.

## 3. Exploratory analysis *(Member 2)*
3.1 Distribution of Yam Yield

The exploratory analysis examined yam yield across 2,360 farm records in the cleaned dataset. The mean yield was 9.64 tonnes per hectare (t/ha), with a standard deviation of 2.94 t/ha. Yield ranged from 1.50 t/ha to 18.70 t/ha, while the median was 9.71 t/ha. The first and third quartiles were 7.71 t/ha and 11.61 t/ha, respectively. These results indicate variation in productivity among the farms included in the dataset.

3.2 Key Findings

The exploratory analysis produced the following key findings:

Differences across Local Government Areas: Akwanga recorded the highest mean yield at 11.10 t/ha, followed by Toto at 11.00 t/ha and Wamba at 10.92 t/ha. Kokona recorded the lowest mean yield at 7.94 t/ha.

Staking and yield: Farms that practised staking had a higher mean yield of 10.46 t/ha, compared with 8.83 t/ha among farms that did not practise staking. This represents a difference of 1.63 t/ha.

Rainfall and yield: The rainfall relationship was curved rather than linear. The LOWESS plot showed a hill-shaped pattern, suggesting that both insufficient and excessive rainfall were associated with lower yields. This explains why the ordinary linear correlation between rainfall and yield was weak: a straight-line measure does not adequately capture a curved relationship.

Gender differences in yield and farm resources: Male farmers recorded a slightly higher mean yield (9.73 t/ha) than female farmers (9.40 t/ha). The tables also showed differences in access to farming resources and support. Male farmers had a higher average farm size (1.52 ha, compared with 1.13 ha for female farmers), fertiliser use (110.66 kg/ha, compared with 105.25 kg/ha) and extension visits (1.53, compared with 0.80).

Access to credit, staking and cooperatives: The proportion of male farmers reporting access to credit was 29.0%, compared with 13.9% of female farmers. Similarly, 55.4% of male farmers practised staking, compared with 35.1% of female farmers. Cooperative membership was reported by 43.1% of male farmers and 28.4% of female farmers.

3.3 Discussion of the Gender Comparison

Although male farmers recorded a slightly higher average yield than female farmers, the difference should not automatically be attributed to gender. The comparison tables suggest that differences in access to productive resources and agricultural support may help explain the observed gap. Female farmers in the dataset reported smaller average farm sizes, fewer extension visits, lower access to credit, lower cooperative membership and less use of staking.

These findings suggest that unequal access to resources and support services may be relevant to understanding differences in farm productivity. However, the descriptive comparisons alone cannot establish the causes of the yield difference. Further statistical testing and regression analysis are therefore necessary to examine whether the observed gender difference remains after accounting for other factors.

Overall, the exploratory analysis suggests that yam yield varies across LGAs and farming practices, while rainfall has a non-linear relationship with yield. It also highlights differences in resource access between male and female farmers that warrant further investigation.

Figure 1: Mean yam yield by seed source and staking practice.

![Yam yield by seed type and staking practice](../figures/fig1_yield_by_seed_and_staking.png)

## 4. Hypothesis tests *(Member 3)*

Three hypotheses were tested to examine the relationships between staking, cooperative membership, access to credit and yam yield. Welch’s independent-samples *t*-test was used for comparisons of mean yield, while the chi-square test of independence was used to examine the association between cooperative membership and access to credit. Effect sizes were also considered to assess the magnitude of the observed relationships.

### 4.1 H1: Staking and Yam Yield

H1 proposed that farms that stake their yam vines have a higher mean yield than farms that do not. A Welch’s independent-samples *t*-test showed that farms practising staking had a significantly higher mean yield (*M* = 10.46, *n* = 1,174) than farms that did not practise staking (*M* = 8.83, *n* = 1,186). The mean difference was **1.63 t/ha**, with a 95% confidence interval of **[1.40, 1.85]**. This difference was statistically significant, Welch’s *t* = 13.99, *p* < .001, Cohen’s *d* = 0.58. The effect size indicates a moderate difference between the two groups. Therefore, the findings support H1.

### 4.2 H2: Cooperative Membership and Access to Credit

H2 proposed that cooperative members are more likely to have access to credit. A chi-square test of independence showed a statistically significant association between cooperative membership and access to credit, χ²(1, *N* = 2,360) = 205.63, *p* < .001, Cramér’s *V* = 0.30.

The cross-tabulation showed that **40.8%** of cooperative members had access to credit, compared with **14.6%** of farmers who were not cooperative members. Conversely, 59.2% of cooperative members had no access to credit, compared with 85.4% of non-members. Cramér’s *V* of 0.30 indicates a meaningful association between the two categorical variables. These findings support H2, although the association does not establish that cooperative membership directly causes access to credit.

### 4.3 H3: Gender and Yam Yield

H3 proposed that mean yam yield differs between male and female farmers. The Welch’s independent-samples *t*-test showed that male farmers had a mean yield of **9.73 t/ha**, while female farmers had a mean yield of **9.40 t/ha**. The mean difference (male minus female) was **0.33 t/ha**. This difference was statistically significant, Welch’s *t* = 2.47, *p* = .014. Thus, the unadjusted comparison supports H3.

However, this result should be interpreted alongside the descriptive comparisons in Section 3. Female farmers reported lower levels of staking, access to credit, cooperative membership and extension visits. The difference in mean yield therefore does not necessarily reflect gender itself. The multiple regression analysis in the next section examines whether the gender difference remains after accounting for farming practices and other relevant factors.

### 4.4 Summary of Hypothesis Tests

Overall, the results support all three hypotheses in their respective unadjusted tests. Staking was associated with higher mean yam yield, cooperative membership was associated with access to credit, and male farmers had a slightly higher mean yield than female farmers. The gender result requires further interpretation because differences in access to resources may help explain the observed gap.

### Table 1. Descriptive statistics by staking practice

| Variable | Statistic | Not staked (*n* = 1,186) | Staked (*n* = 1,174) |
|---|---|---:|---:|
| Yield (t/ha) | Mean | 8.83 | 10.46 |
| | SD | 2.84 | 2.81 |
| Fertiliser (kg/ha) | Mean | 108.84 | 109.46 |
| | SD | 86.26 | 90.64 |
| Farm size (ha) | Mean | 1.43 | 1.40 |
| | SD | 1.84 | 0.94 |
| Weeding frequency | Mean | 2.48 | 2.48 |
| | SD | 0.86 | 0.86 |
| Extension visits | Mean | 1.11 | 1.55 |
| | SD | 1.28 | 1.48 |

*Note.* Values are means and standard deviations. The table is based on the cleaned dataset. The descriptive statistics show that the staked group had a higher mean yield and more extension visits, while average fertiliser use, farm size and weeding frequency were relatively similar between the groups.

## 5. Regression analysis *(Member 3)*
## 5. Regression Analysis

### 5.1 Model Specification and Sample Size

A multiple linear regression model was used to examine the relationship between yam yield and selected farmer, farm, socioeconomic and agricultural-practice characteristics. The dependent variable was yam yield, measured in tonnes per hectare (t/ha). The model was designed to estimate the relationship between these explanatory variables and yield while accounting for the influence of other variables included in the analysis.

The regression analysis used fewer observations than the 2,360 records in the cleaned dataset because some observations had missing values in one or more of the variables required for the model. Regression estimation therefore used records with complete information for the variables included in the model. This reduced sample size should be reported as **[insert regression N from notebook]**.

### 5.2 Model Fit and Non-linear Relationships

The initial regression model achieved an adjusted R² of **0.523**, indicating that it explained approximately 52.3% of the variation in yam yield after accounting for the number of explanatory variables. A revised model incorporating squared terms for rainfall and mound density achieved a higher adjusted R² of **0.599**. This represents an improvement in explanatory power and suggests that the relationships between some farm characteristics and yield are not entirely linear.

The squared rainfall term allows the model to capture a curved relationship between rainfall and yam yield. In particular, the results are consistent with the exploratory analysis, which suggested that yield may be lower under both insufficient and excessive rainfall conditions. The squared mound-density term similarly allows the relationship between mound density and yield to change at different levels of planting density, rather than assuming that every additional unit has the same effect.

### 5.3 Interpretation of Important Coefficients

The regression coefficients represent the estimated association between each explanatory variable and yam yield, holding the other variables in the model constant. Positive coefficients indicate an increase in predicted yield, while negative coefficients indicate a decrease.

The most important coefficients should be reported with their estimated sizes, measurement units and 95% confidence intervals. In particular, the discussion should cover the effects of staking, rainfall and its squared term, mound density and its squared term, and other important farming or socioeconomic variables identified by the model.

**[Insert the four to six leading coefficients from the regression output, including their estimates, 95% confidence intervals and p-values. Interpret each in terms of its direction and practical size.]**

### 5.4 The Gender Yield Gap: Raw and Adjusted Differences

The unadjusted comparison showed that male farmers had an average yield approximately **0.33 t/ha higher** than female farmers (9.73 t/ha compared with 9.40 t/ha). This raw difference was statistically significant in the gender comparison test (*p* = .014).

However, after controlling for other relevant farm and farmer characteristics in the regression model, the estimated gender difference changed direction. The adjusted difference was approximately **0.20 t/ha in favour of female farmers**, with a 95% confidence interval of **[-0.01, 0.40]** and *p* = .059. Because the confidence interval includes zero and the p-value is slightly above .05, the adjusted difference was not statistically significant at the conventional 5% level.

This change suggests that the initial yield gap may partly reflect differences in the characteristics and resources of male- and female-managed farms rather than gender alone. The descriptive analysis showed that female farmers reported lower rates of staking, credit access, cooperative membership and extension visits. Once relevant characteristics were controlled for, the initial male yield advantage was no longer evident. This highlights the importance of considering differences in access to productive resources when interpreting gender-related productivity gaps.

### 5.5 Regression Assumption Checks

The regression model was assessed using diagnostic checks to examine whether the assumptions of linear regression were reasonably satisfied. These checks should include an assessment of the residual distribution, residuals against fitted values, potential heteroscedasticity, multicollinearity and influential observations. The results of these diagnostics should be reported before drawing firm conclusions from the coefficient estimates.

### 5.6 Regression Coefficient Plot

Figure 2 presents the estimated regression coefficients and their confidence intervals. Coefficients to the right of zero indicate positive associations with yam yield, while coefficients to the left indicate negative associations. Confidence intervals that cross zero indicate that the corresponding coefficient is not statistically significant at the 5% level.


![Figure 2: Farm practices associated with yam yield (regression coefficients with 95% CIs)](../figures/fig2_regression_coefficients.png)
Overall, the regression analysis indicates that the selected explanatory variables account for a substantial proportion of the variation in yam yield. The improvement in adjusted R² after including squared terms also demonstrates the importance of allowing for non-linear relationships. Furthermore, the difference between the raw and adjusted gender comparisons suggests that unequal access to farm resources and support may help explain the observed unadjusted yield gap.


## 6. Predicting yield with machine learning *(Member 4)*
6.1 Features and Model Development

Machine learning techniques were used to investigate whether yam yield could be predicted from farm and farmer characteristics. The prediction task used explanatory features relating to farmer demographics, farm characteristics, agricultural practices and access to agricultural resources. The target variable was yam yield, measured in tonnes per hectare (t/ha).

The dataset was divided into training and test sets. The training set was used to fit the models and compare their predictive performance, while the test set was reserved for evaluating the selected model on observations that had not been used during training. This separation provides a more realistic assessment of how well the model may predict yield for new farm records.

Four machine learning models were compared using cross-validation: [insert the four model names from Table 3]. Cross-validation involved evaluating model performance across multiple training and validation splits, reducing reliance on the results from a single split.

6.2 Comparison of Machine Learning Models

Table 3 presents the cross-validation performance of the four models. The comparison provides a basis for selecting the model with the strongest predictive performance while considering the consistency of its results.

Table 3. Cross-validation comparison of machine learning models

[Insert the contents of results/table3_model_comparison_cv.csv here.]

The model selected for final evaluation was [insert selected model], because it achieved the strongest overall cross-validation performance based on the evaluation criteria. Its performance was then assessed using the separate test set.

6.3 Final Test-Set Performance

On the held-out test set, the selected model achieved an R² of [insert test R²], an MAE of [insert test MAE] t/ha, and an RMSE of [insert test RMSE] t/ha.

The R² indicates how much of the variation in actual yam yield was explained by the model's predictions on the test data. The mean absolute error (MAE) measures the average absolute difference between predicted and actual yield. In practical terms, an MAE of [insert test MAE] t/ha means that the model's predictions were typically about [insert test MAE] t/ha away from the observed yields. The RMSE also measures prediction error but gives greater weight to larger errors.

These results provide an indication of the model's predictive accuracy on data that were not used during training.

6.4 Data Leakage Experiment

A data leakage experiment was conducted to examine how the inclusion of information unavailable at prediction time could affect model performance. Two variables were particularly important in this regard: harvest revenue and the number of tubers harvested per hectare. Both variables are measured or become known after harvesting and are therefore not appropriate predictors when the aim is to forecast yield before harvest.

Including such variables can make a model appear more accurate than it would be in a real-world prediction situation. This happens because the model receives information that is closely related to, or partly determined by, the outcome it is supposed to predict. Consequently, its performance may be artificially inflated.

The leakage experiment therefore highlights the importance of selecting predictors based on when the information would actually be available. For a realistic pre-harvest prediction task, variables such as harvest revenue and harvested tuber counts should be excluded, even if their inclusion improves the model's statistical performance.

6.5 Feature Importance

Figure 4 presents the feature-importance results for the selected prediction model. Feature importance identifies which input variables contributed most to the model's predictive performance. Variables with higher importance had a greater influence on the model's predictions than variables with lower importance.

However, feature importance should not be interpreted as evidence of causation. A variable may be important because it is correlated with another influential factor, or because the model uses it to identify patterns in the dataset. It does not demonstrate that changing that variable would directly cause yam yield to increase or decrease. The results should therefore be interpreted as predictive relationships rather than proof of causal effects.

6.6 Summary of Machine Learning Findings

Overall, the machine learning analysis compared four predictive models and selected the strongest-performing model using cross-validation. Its final performance was assessed on a separate test set using R², MAE and RMSE. The leakage experiment demonstrated why predictors must be selected according to their availability at the time a prediction is intended to be made. Finally, the feature-importance analysis identified variables that contributed to prediction, while recognising that predictive importance does not establish causation.


![Figure 3: Predicted vs actual yield on the test set](../figures/fig3_predicted_vs_actual.png)

![Figure 4: Permutation feature importance](../figures/fig4_feature_importance.png)

## 7. The Streamlit app *(Member 5)*
7.1 Purpose and functionality

A Streamlit application was developed to make the project’s yam-yield analysis accessible through a simple interactive interface. Instead of requiring users to run the analysis notebook or write Python code, the app allows users to enter farm-related information and view a predicted yam yield based on the machine-learning model developed in this study.

The app is intended as a demonstration and learning tool for people interested in yam production, including farmers, agricultural extension workers, students, and researchers. It illustrates how information about farm characteristics and production practices can be used to generate a yield estimate and demonstrates how machine-learning methods can support agricultural data analysis.

### Figure 5: Streamlit application — About page
![Figure 7: The About tab of the app.](../figures/app_about.png)

### Figure 6: Streamlit application — Explore page
![Streamlit Explore page](..figures/app_explore.png)

### Figure 7: Streamlit application — Prediction page
![Streamlit Prediction page](..figures/app_predict.png)

7.2. Limitations

The app has several important limitations. First, it was developed using a synthetic educational dataset rather than verified field-survey observations. Its predictions should therefore be treated as demonstrations of the modelling process, not as reliable estimates of actual farm performance.

Second, the model is most appropriate for inputs that fall within the ranges and categories represented in its training data. Predictions for farms with substantially different characteristics may be unreliable because the model has not been validated for those conditions.

Finally, the app predicts associations learned from the data; it does not establish cause-and-effect relationships. For example, a higher predicted yield associated with a particular farming practice does not prove that adopting that practice will necessarily increase yield. Real-world recommendations would require validation using representative farm data and appropriate agricultural research.

Overall, the Streamlit app provides an accessible way to demonstrate the project's predictive model while making its assumptions and limitations clear.




## 8. Discussion and limitations *(everyone)*
8.1 Discussion of findings

The study examined the relationship between farm practices, farmer characteristics, access to resources, and yam yield in the dataset. Taken together, the analyses provide an exploratory picture of how differences in farming practices and socioeconomic conditions may be associated with yield.

The findings can help identify areas that deserve further attention from farmers and agricultural extension officers. In particular, practices and resources that show favourable relationships with yield may be useful priorities for further investigation. However, these relationships should be interpreted as associations rather than proof that a particular practice directly increases production.

The results also highlight the importance of considering farmers' access to resources and support when discussing agricultural productivity. Recommendations should therefore consider not only farm-level practices but also the circumstances that may affect farmers' ability to adopt them.

8.2 Practical implications

The analysis can serve as a starting point for discussions between farmers, extension officers, and agricultural researchers. Practices that were associated with higher yields in the analysis may be considered promising areas for demonstration, training, and further field evaluation.

Extension officers should avoid presenting the model's findings as guaranteed outcomes. Instead, they can use them to guide questions about farm management, identify practices worth testing, and encourage farmers to keep records of inputs and harvest outcomes. Any recommendation should also consider local soil, rainfall, farm conditions, and the resources available to individual farmers.

8.3 Limitations

Several limitations affect how the findings should be interpreted.

Synthetic dataset: The analysis used synthetic data created for educational purposes rather than verified observations collected from actual farms. Consequently, the results cannot be treated as empirical evidence of yam production conditions across Nasarawa State or generalised to all farmers in the state.

Observational analysis: The statistical tests and regression models identify relationships between variables, but they do not establish cause and effect. For example, an association between a farming practice and higher yield does not prove that the practice alone caused the difference. Other characteristics of farms and farmers may contribute to the observed relationship.

Missing data and listwise deletion: Some variables contained missing observations. In the regression analysis, listwise deletion meant that records with missing values in variables required by the model were excluded. This reduced the number of observations available for regression and may have affected the results if the excluded records differed systematically from those retained.

Possible unmeasured confounding: Other factors that could influence yam yield may not have been included in the dataset or analysis. These could include differences in farm management, local environmental conditions, input quality, and other circumstances affecting production. Their omission may influence the estimated relationships between the variables that were analysed.

Limits of model generalisation: The machine-learning model was trained on a particular dataset and is most appropriate for farms with characteristics similar to those represented in its training data. Predictions for farms with values or conditions outside the training ranges may be unreliable. The model should therefore not be treated as a universal yield estimator.

8.4 Overall interpretation

Overall, the project demonstrates how statistical analysis and machine learning can be used to explore factors associated with yam yield and communicate findings through an interactive application. The results provide a useful educational demonstration of agricultural data analysis. However, the synthetic nature of the dataset, observational design, missing data, and limits of model generalisation mean that the findings should be treated as exploratory. Further research using representative data collected from real farms would be necessary before making firm agricultural recommendations.

## 9. Conclusion *(Member 5)*

The analysis of the synthetic dataset identified pest and disease management as the practice most strongly associated with yam yield, with high pest pressure linked to a 3.68 t/ha reduction in yield. Other practices associated with higher yields included using certified seed (+2.20 t/ha), staking (+1.56 t/ha), fertiliser application, organic manure use, and early planting, while intercropping was associated with lower yields. Although female farmers initially showed a small yield disadvantage of 0.33 t/ha, this difference was no longer statistically significant after accounting for farming practices and access to resources, highlighting the importance of improving women's access to staking, extension services, and credit. The linear regression model predicted yields on unseen farms with a typical error of approximately 1.4 t/ha using pre-harvest information, and the Streamlit application provides an interactive way to explore these predictions; however, because the dataset is synthetic and observational, the findings represent associations and demonstrate a data science workflow rather than evidence about actual farms in Nasarawa State.

## 10. What we learned as a team *(everyone, ~1 short paragraph each, optional but encouraged)*

Working on this project helped us develop practical skills in data cleaning, exploratory data analysis, statistical testing, machine learning, and application development. One of our main challenges was handling missing values, inconsistent data entries, and selecting appropriate methods for analysing the dataset. We also learned the importance of checking for data leakage and interpreting model results carefully rather than relying only on prediction accuracy. If we were to repeat the project, we would improve our planning, communicate more frequently, and agree on coding standards and file structures earlier. We used Git and GitHub to collaborate by maintaining a shared project repository, tracking changes to our code and files, and combining contributions from different team members. This helped us understand the importance of version control, teamwork, and clear communication when completing a data science project.
---

## References
No external citation

## Appendix: reproducibility
## Appendix: Reproducibility

This appendix provides the information required to access, reproduce, and review the project.

- **GitHub Repository:** [https://github.com/samtomtit84-max/nsuk-ds-group-06]

- **Installation and execution instructions:**
  1. Install the project dependencies:
     ```bash
     pip install -r requirements.txt
     ```
  2. Open `notebooks/group_project.ipynb` in Jupyter Notebook.
  3. Select **Run All** to execute the notebook cells and reproduce the analysis.
  4. Launch the Streamlit application:
     ```bash
     streamlit run app/streamlit_app.py
     ```

- **AI Use Statement:** See [`docs/AI_USE_STATEMENT.md`](../docs/AI_USE_STATEMENT.md).

- **Team Contributions:** See [`CONTRIBUTIONS.md`](../CONTRIBUTIONS.md).