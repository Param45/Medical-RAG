from eval.crosscheck_facts import compare

PAGE = {
    "doc_date": "2018-03-20",
    "diagnoses": [{"name": "Pleural effusion", "status": "present"}, {"name": "Ascites", "status": "negated"}],
    "labs": [{"test": "Hemoglobin", "values": {"2018-02-21": "11.0", "2018-04-08": "9.9"}}],
    "biomarkers": [{"marker": "HER2/neu", "value": "negative", "detail": "1+"}],
    "medications": [{"name": "Paclitaxel", "dose": "80 mg", "given": True}],
}


def test_agreeing_readings_raise_nothing():
    gpt = {"doc_date": "2018-03-20",
           "diagnoses": [{"name": "Right pleural effusion", "status": "present"}, {"name": "Ascites", "status": "negated"}],
           "labs": [{"test": "Haemoglobin Hb", "value": "11", "date": "2018-02-21"},
                    {"test": "Hemoglobin", "value": "9.90", "date": "2018-04-08"}],
           "biomarkers": [{"marker": "Her 2 neu", "value": "Negative"}],
           "medications": [{"name": "Paclitaxel (Taxol)", "given": True}]}
    assert compare(PAGE, gpt) == []


def test_hard_disagreements_are_flagged():
    gpt = {"doc_date": "2018-03-21",
           "diagnoses": [{"name": "Ascites", "status": "present"}, {"name": "Bone metastases", "status": "present"}],
           "labs": [{"test": "Hemoglobin", "value": "8.9", "date": "2018-04-08"}],
           "biomarkers": [{"marker": "HER2", "value": "positive"}],
           "medications": [{"name": "Paclitaxel", "given": False}]}
    kinds = sorted(d["kind"] for d in compare(PAGE, gpt))
    assert kinds == ["biomarker_value", "diagnosis_only_in_gpt", "diagnosis_status", "doc_date",
                     "lab_value", "medication_given"]
