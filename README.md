# Fake-Drug-Detection-MVP



## Project Title & Overview

**Title:** Fake Drug Text/Barcode Checker

**Overview:** This project delivers a Minimum Viable Product (MVP) aimed at flagging unverified or counterfeit pharmaceuticals in Nigeria. By leveraging data scraped from the NAFDAC Green Book and advanced machine learning techniques, the system helps identify suspicious drug entries based on their registration details, textual descriptions, and NAFDAC Registration Numbers (NRNs). This is a capstone project for 3MTT AI/ML learning track.

## Dataset Summary

The model was trained on a mixed dataset comprising:

*   **Genuine Records:** 9020 legitimate drug entries scraped directly from the official NAFDAC Green Book portal (`https://greenbook.nafdac.gov.ng/`). These records include product names, active ingredients, applicant names, NRNs, and other relevant details.
*   **Synthetic Suspicious Cases:** 2000 artificially generated examples designed to mimic characteristics of counterfeit drugs. These were created by introducing specific types of errors into genuine records, such as:
    *   **NRN Format Errors:** Incorrect NAFDAC number structures.
    *   **Entity Mismatches:** Swapping product names, ingredients, or applicant names between different records.
    *   **Typos/Fuzzy Misspellings:** Introducing slight typographical errors in product names.

The final combined dataset for training and evaluation consists of **11,020 records** (9020 genuine, 2000 synthetic suspicious).

## Architecture & Methodology

The solution employs a multi-step process:

1.  **Data Scraping & Preprocessing:**
    *   Utilized `requests` and `BeautifulSoup` to access and parse the NAFDAC Green Book portal. Due to dynamic content loading, network requests were inspected to identify and fetch data directly from an API endpoint.
    *   Implemented pagination to retrieve all 9020 genuine records.
    *   Initial cleaning involved flattening nested JSON structures within columns, handling missing values by dropping empty columns, converting data types (e.g., date/time fields to `datetime` objects), and filling categorical NaNs with 'Unknown'.

2.  **Synthetic Data Generation:**
    *   Developed functions to introduce NRN format errors, entity mismatches, and typos into a subset of genuine records to create realistic negative examples. These were labeled as 'suspicious' (`genuine = 0`).

3.  **Feature Engineering:**
    *   **NRN Existence Check:** A boolean feature indicating if an NRN is present in the set of known genuine NRNs.
    *   **NRN Pattern Validation:** A boolean feature checking if an NRN conforms to predefined NAFDAC NRN regex patterns.
    *   **Text Similarity (TF-IDF + Cosine Similarity):** Combined `product_name`, `ingredient_name`, and `applicant_name` into a single text feature. `TfidfVectorizer` (fitted on genuine data) was used to convert text into numerical vectors. Cosine similarity was then computed to find the maximum similarity of a given record to any genuine product.

4.  **Model Training & Optimization:**
    *   A `GradientBoostingClassifier` was chosen for its robustness. Features were preprocessed using `OneHotEncoder` for categorical variables.
    *   Hyperparameter tuning was performed using `GridSearchCV`, optimizing for **recall of the 'suspicious' class (Class 0)** to minimize false negatives.

## Evaluation Results

The performance of the tuned `GradientBoostingClassifier` on the test set is as follows:

*   **Accuracy:** 0.890
*   **ROC AUC Score:** 0.769

**Confusion Matrix:**
```
[[ 214  186]
 [  56 1748]]
```
*   **Interpretation of Confusion Matrix:**
    *   **True Negatives (Suspicious Correctly Identified):** 214
    *   **False Positives (Genuine Incorrectly Flagged as Suspicious):** 186
    *   **False Negatives (Suspicious Missed):** 56
    *   **True Positives (Genuine Correctly Identified):** 1748

**Classification Report Summary (for Suspicious/Class 0 and Genuine/Class 1):**

| Class       | Precision | Recall | F1-Score |
| :---------- | :-------- | :----- | :------- |
| Suspicious  | 0.79      | 0.54   | 0.64     |
| Genuine     | 0.90      | 0.97   | 0.94     |
| **Weighted Avg** | **0.88**  | **0.89** | **0.88** |

*   **Recall for Suspicious (Class 0):** The model correctly identifies 54% of all truly suspicious drugs. This was the primary optimization target during tuning.
*   **Precision for Suspicious (Class 0):** When the model predicts a drug is suspicious, it is correct 79% of the time.

## Suggestions for Improvement:

Given the primary goal of identifying counterfeit drugs, improving the recall for the 'Suspicious' class (Class 0) should be the main focus, even if it means a slight reduction in precision. This minimizes the risk of missing dangerous products.

1. **Further Hyperparameter Tuning:** Re-tune the `GradientBoostingClassifier` (or other models) with an even greater emphasis on recall for Class 0. 
2. **Advanced Ensemble Methods:** Experiment with other advanced ensemble techniques like XGBoost, LightGBM, or CatBoost, which are often state-of-the-art for tabular data and can provide better performance than traditional Gradient Boosting.
3. **Anomaly Detection Techniques:** Given that counterfeit drugs are likely anomalies compared to genuine ones, consider incorporating unsupervised anomaly detection algorithms (e.g., Isolation Forest, One-Class SVM) to complement the supervised classification.
4. **Threshold Adjustment:**  Adjusting the classification threshold for the 'suspicious' probability can directly impact recall. A lower threshold for predicting 'suspicious' will increase recall (catch more counterfeits) but might also increase false positives. The optimal threshold should be determined based on the operational cost of false positives vs. false negatives.
5. **Expand Negative Data:** While synthetic data is valuable, access to real-world counterfeit data (e.g., historical seizure records, NAFDAC public alerts for unregistered products) would significantly enhance the model's ability to recognize actual fraudulent patterns.

### Additional Features for Identifying Counterfeit Drugs:

To achieve more robust counterfeit detection, consider integrating the following additional features:

* **Batch Number/Manufacturing Date Anomalies:** If available, analyze patterns in batch numbers or manufacturing/expiry dates. Counterfeits might have inconsistent date formats, implausible dates (e.g., in the future), or batch numbers that don't conform to expected internal patterns.
* **Supplier/Distributor Network Analysis:** (Requires external data) Information on authorized suppliers and distributors could be a strong feature. If a product is linked to an unauthorized channel, it's suspicious.
* **Packaging/Labeling Text Analysis:** (Advanced) Analyze text found on packaging for common misspellings, grammatical errors, or deviations from official labeling. This would likely require OCR (Optical Character Recognition) on images and then text similarity analysis.
* **Barcode/QR Code Validation:** (Requires external data) Integrate a module that validates barcodes or QR codes against an authentic database. Invalid or non-existent codes would be a strong indicator of counterfeiting.
* **Geospatial Information:**  If the location of sale or manufacturing is known, analyze if it aligns with authorized distribution regions or known counterfeit hotspots.
* **Sentiment Analysis (User Reviews/Complaints):**  Public feedback or complaints related to a drug product could be indicative of quality issues that might be linked to counterfeiting.
* **Image Analysis (Visual Inspection Features):** With images of the drugs/packaging are available, deep learning models could be trained to identify visual discrepancies, such as incorrect fonts, logos, or packaging design errors.
By implementing a combination of these improvements and additional features, the system can evolve into a more comprehensive and reliable tool for combating fake drugs.

## How to Run

### 1. In Google Colab

1.  **Open the Notebook:** Click on the provided Google Colab link for this notebook.
2.  **Run All Cells:** Go to `Runtime > Run all` to execute all the code cells sequentially. This will scrape data, train the model, and launch the Gradio interface.
3.  **Interact with Gradio:** Once the Gradio interface is launched (typically in the last code cell), you will see a public URL. Click on this URL to interact with the drug prediction interface in your browser.

### 2. Local Inference (Using `predict.py` or similar script)

To run inference locally using the trained model, you would typically:

1.  **Download Model Assets:** Download the saved model (`tuned_gradient_boosting_model.joblib`), the `preprocessor` object, `tfidf_vectorizer` object, `genuine_nrns` set, and `nrn_patterns` list, which are all generated and implicitly stored during the notebook execution.
2.  **Create an Inference Script (e.g., `predict.py`):** This script would load the saved model and preprocessor objects, define the `predict_suspicious_drug` function (as implemented in the notebook), and use it to make predictions on new inputs.
3.  **Execute the Script:** Run `python predict.py` (or similar command) from your terminal, providing the necessary drug details as arguments or via an interactive prompt.

**Note:** Ensure all required libraries (`pandas`, `numpy`, `sklearn`, `joblib`) are installed in your local environment (`pip install -r requirements.txt`).
