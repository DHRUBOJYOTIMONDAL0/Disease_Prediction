// API

const API_URL = "http://localhost:5001";


// WAIT FOR HTML
document.addEventListener("DOMContentLoaded", () => {

    console.log("Disease Prediction App started");


    // ELEMENTS

    const modelSelect =
        document.getElementById("modelSelect");

    const symptomInput =
        document.getElementById("symptomInput");

    const analyzeButton =
        document.getElementById("analyzeButton");

    const detectedCount =
        document.getElementById("detectedCount");

    const detectedSymptomsContainer =
        document.getElementById(
            "detectedSymptomsContainer"
        );

    const predictButton =
        document.getElementById("predictButton");

    const resultCard =
        document.getElementById("resultCard");

    const diseaseResult =
        document.getElementById("diseaseResult");

    const confidenceValue =
        document.getElementById("confidenceValue");

    const confidenceBar =
        document.getElementById("confidenceBar");

    const modelResult =
        document.getElementById("modelResult");

    // SHAP ELEMENTS
    const shapSection =
        document.getElementById("shapSection");

    const shapList =
        document.getElementById("shapList");


    // CHECK ELEMENTS
  

    console.log("Elements:");

    console.log({
        modelSelect,
        symptomInput,
        analyzeButton,
        detectedCount,
        detectedSymptomsContainer,
        predictButton,
        resultCard
    });


    if (
        !modelSelect ||
        !symptomInput ||
        !analyzeButton ||
        !detectedCount ||
        !detectedSymptomsContainer ||
        !predictButton
    ) {

        console.error(
            "Required HTML elements are missing."
        );

        return;

    }


    // VARIABLES

    let symptoms = [];

    let selectedSymptoms = new Set();


    // NATURAL LANGUAGE MAPPING
  

    const aliases = {

        // Fever
        "fever": "high_fever",
        "high fever": "high_fever",
        "high temperature": "high_fever",
        "temperature": "high_fever",
        "body is hot": "high_fever",
        "my body is hot": "high_fever",
        "body feels hot": "high_fever",
        "my body feels hot": "high_fever",
        "hot body": "high_fever",
        "feeling hot": "high_fever",
        "i feel hot": "high_fever",
        "i am hot": "high_fever",
        "very hot": "high_fever",
        "is hot": "high_fever",
        "hot": "high_fever",


        // Headache
        "headache": "headache",
        "head ache": "headache",
        "head pain": "headache",
        "pain in head": "headache",
        "pain on head": "headache",
        "my head hurts": "headache",
        "head hurts": "headache",
        "i have headache": "headache",
        "i have a headache": "headache",


        // Chills
        "chills": "chills",
        "chill": "chills",
        "feeling chills": "chills",
        "i have chills": "chills",
        "i am having chills": "chills",


        // Shivering
        "shivering": "shivering",
        "shiver": "shivering",
        "i am shivering": "shivering",


        // Pain behind eyes
        "pain behind my eyes":
            "pain_behind_the_eyes",

        "pain behind the eyes":
            "pain_behind_the_eyes",

        "pain behind eyes":
            "pain_behind_the_eyes",

        "pain behind my eye":
            "pain_behind_the_eyes",

        "eye pain":
            "pain_behind_the_eyes",

        "eyes hurt":
            "pain_behind_the_eyes",

        "my eyes hurt":
            "pain_behind_the_eyes",


        // Back pain
        "back pain":
            "back_pain",

        "back ache":
            "back_pain",

        "backache":
            "back_pain",

        "my back hurts":
            "back_pain",

        "my back is hurting":
            "back_pain",

        "back is hurting":
            "back_pain",

        "pain in my back":
            "back_pain",

        "pain in back":
            "back_pain",

        "lower back pain":
            "back_pain",

        "pain in my lower back":
            "back_pain",

        "my lower back hurts":
            "back_pain",

        "waist pain":
            "back_pain",


        // Cough
        "cough":
            "cough",

        "coughing":
            "cough",

        "i am coughing":
            "cough",

        "i have cough":
            "cough",

        "i have a cough":
            "cough",


        // Vomiting
        "vomiting":
            "vomiting",

        "vomit":
            "vomiting",

        "throwing up":
            "vomiting",

        "throw up":
            "vomiting",

        "i am vomiting":
            "vomiting",


        // Nausea
        "nausea":
            "nausea",

        "feeling nauseous":
            "nausea",

        "feel nauseous":
            "nausea",

        "i feel nauseous":
            "nausea",


        // Stomach pain
        "stomach pain":
            "stomach_pain",

        "stomach ache":
            "stomach_pain",

        "stomach hurts":
            "stomach_pain",

        "my stomach hurts":
            "stomach_pain",

        "pain in my stomach":
            "stomach_pain",


        // Joint pain
        "joint pain":
            "joint_pain",

        "pain in joints":
            "joint_pain",

        "my joints hurt":
            "joint_pain",


        // Muscle pain
        "muscle pain":
            "muscle_pain",

        "muscle ache":
            "muscle_pain",

        "body pain":
            "muscle_pain",

        "body aches":
            "muscle_pain",


        // Fatigue
        "fatigue":
            "fatigue",

        "tired":
            "fatigue",

        "very tired":
            "fatigue",

        "feeling tired":
            "fatigue",

        "i feel tired":
            "fatigue",


        // Weakness
        "weakness":
            "muscle_weakness",

        "feeling weak":
            "muscle_weakness",

        "i feel weak":
            "muscle_weakness",


        // Runny nose
        "runny nose":
            "runny_nose",

        "running nose":
            "runny_nose",

        "nose is running":
            "runny_nose",


        // Sneezing
        "sneezing":
            "continuous_sneezing",

        "sneeze":
            "continuous_sneezing",

        "continuous sneezing":
            "continuous_sneezing",


        // Breathlessness
        "breathlessness":
            "breathlessness",

        "shortness of breath":
            "breathlessness",

        "difficulty breathing":
            "breathlessness",

        "hard to breathe":
            "breathlessness",


        // Chest pain
        "chest pain":
            "chest_pain",

        "pain in chest":
            "chest_pain",

        "my chest hurts":
            "chest_pain",


        // Diarrhea
        "diarrhea":
            "diarrhoea",

        "diarrhoea":
            "diarrhoea",

        "loose motion":
            "diarrhoea",

        "loose motions":
            "diarrhoea",


        // Constipation
        "constipation":
            "constipation",

        "constipated":
            "constipation",


        // Acidity
        "acidity":
            "acidity",

        "acid reflux":
            "acidity",

        "heartburn":
            "acidity",


        // Indigestion
        "indigestion":
            "indigestion",


        // Appetite
        "loss of appetite":
            "loss_of_appetite",

        "no appetite":
            "loss_of_appetite",

        "lack of appetite":
            "loss_of_appetite",


        // Weight loss
        "weight loss":
            "weight_loss",

        "losing weight":
            "weight_loss",


        // Weight gain
        "weight gain":
            "weight_gain",

        "gaining weight":
            "weight_gain",


        // Sweating
        "sweating":
            "sweating",

        "excessive sweating":
            "sweating",


        // Dizziness
        "dizziness":
            "dizziness",

        "dizzy":
            "dizziness",

        "feeling dizzy":
            "dizziness",


        // Blurred vision
        "blurred vision":
            "blurred_and_distorted_vision",

        "blurry vision":
            "blurred_and_distorted_vision",

        "distorted vision":
            "blurred_and_distorted_vision",


        // Red eyes
        "red eyes":
            "redness_of_eyes",

        "red eye":
            "redness_of_eyes",

        "eyes are red":
            "redness_of_eyes",


        // Yellow skin
        "yellow skin":
            "yellowish_skin",

        "yellowish skin":
            "yellowish_skin",

        "skin is yellow":
            "yellowish_skin",


        // Dark urine
        "dark urine":
            "dark_urine",

        "urine is dark":
            "dark_urine",


        // Itching
        "itching":
            "itching",

        "itchy":
            "itching",

        "skin is itchy":
            "itching",

        "my skin is itchy":
            "itching",


        // Rash
        "skin rash":
            "skin_rash",

        "rash":
            "skin_rash",

        "skin rashes":
            "skin_rash",


        // Sore throat
        "sore throat":
            "throat_irritation",

        "throat irritation":
            "throat_irritation",

        "irritated throat":
            "throat_irritation",

        "throat hurts":
            "throat_irritation",


        // Congestion
        "congestion":
            "congestion",

        "blocked nose":
            "congestion",

        "stuffy nose":
            "congestion",


        // Phlegm
        "phlegm":
            "phlegm",

        "mucus":
            "phlegm",


        // Dehydration
        "dehydration":
            "dehydration",

        "dehydrated":
            "dehydration",


        // Frequent urination
        "frequent urination":
            "polyuria",

        "urinating frequently":
            "polyuria",


        // Burning urination
        "burning urination":
            "burning_micturition",

        "burning while urinating":
            "burning_micturition",

        "painful urination":
            "burning_micturition",


        // Neck pain
        "neck pain":
            "neck_pain",

        "my neck hurts":
            "neck_pain",


        // Knee pain
        "knee pain":
            "knee_pain",

        "my knee hurts":
            "knee_pain",


        // Hip pain
        "hip pain":
            "hip_joint_pain",

        "hip joint pain":
            "hip_joint_pain",


        // Loss of balance
        "loss of balance":
            "loss_of_balance",

        "balance problem":
            "loss_of_balance",

        "difficulty balancing":
            "loss_of_balance"

    };

    // NORMALIZE

    function normalizeText(text) {

        return text
            .toLowerCase()
            .replace(/[.,!?;:()[\]{}]/g, " ")
            .replace(/\s+/g, " ")
            .trim();

    }


    // FORMAT

    function formatSymptomName(symptom) {

        return symptom
            .replace(/_/g, " ")
            .replace(/\s+/g, " ")
            .trim()
            .replace(
                /\b\w/g,
                char => char.toUpperCase()
            );

    }

    // FIND DATASET SYMPTOM

    function findDatasetSymptom(target) {

        const normalizedTarget =
            normalizeText(target);

        return symptoms.find(symptom => {

            return normalizeText(symptom) ===
                normalizedTarget;

        });

    }

    // DETECT


    function detectSymptoms(text) {

        const normalizedText =
            normalizeText(text);

        const detected =
            new Set();


        // ALIAS DETECTION

        Object.entries(aliases)
            .sort(
                (a, b) =>
                    b[0].length - a[0].length
            )
            .forEach(
                ([phrase, datasetSymptom]) => {

                    const normalizedPhrase =
                        normalizeText(phrase);


                    if (
                        normalizedText.includes(
                            normalizedPhrase
                        )
                    ) {

                        const actual =
                            findDatasetSymptom(
                                datasetSymptom
                            );


                        if (actual) {

                            detected.add(actual);

                        }

                    }

                }
            );

        // DIRECT DATASET DETECTION


        symptoms.forEach(symptom => {

            const readable =
                normalizeText(
                    symptom.replace(/_/g, " ")
                );


            if (
                readable.length >= 4 &&
                normalizedText.includes(readable)
            ) {

                detected.add(symptom);

            }

        });


        return detected;

    }

    // DISPLAY DETECTED SYMPTOMS

    function displayDetectedSymptoms() {

        detectedSymptomsContainer.innerHTML = "";


        if (selectedSymptoms.size === 0) {

            detectedSymptomsContainer.innerHTML = `
                <p class="empty-message">
                    No symptoms detected.
                </p>
            `;

            detectedCount.textContent =
                "0 Selected";

            return;

        }


        detectedCount.textContent =
            `${selectedSymptoms.size} Selected`;


        selectedSymptoms.forEach(symptom => {

            const item =
                document.createElement("div");


            item.className =
                "detected-symptom";


            item.textContent =
                formatSymptomName(symptom);


            detectedSymptomsContainer
                .appendChild(item);

        });

    }

    // ANALYZE BUTTON

    analyzeButton.addEventListener(
        "click",
        () => {

            console.log(
                "Analyze button clicked"
            );


            const text =
                symptomInput.value.trim();


            console.log(
                "User entered:",
                text
            );


            if (!text) {

                alert(
                    "Please describe your symptoms first."
                );

                return;

            }


            selectedSymptoms =
                detectSymptoms(text);


            console.log(
                "Detected:",
                [...selectedSymptoms]
            );


            displayDetectedSymptoms();


            if (
                selectedSymptoms.size === 0
            ) {

                alert(
                    "No symptoms detected. " +
                    "Please describe your symptoms more clearly."
                );

            }

        }
    );


    // LOAD SYMPTOMS FROM BACKEND
  

    async function loadSymptoms() {

        try {

            console.log(
                "Loading symptoms..."
            );


            const response =
                await fetch(
                    `${API_URL}/api/symptoms`
                );


            if (!response.ok) {

                throw new Error(
                    `HTTP ${response.status}`
                );

            }


            const data =
                await response.json();


            console.log(
                "Symptoms API:",
                data
            );


            if (
                !data.success ||
                !Array.isArray(
                    data.symptoms
                )
            ) {

                throw new Error(
                    "Invalid API response"
                );

            }


            symptoms =
                data.symptoms;


            console.log(
                `Loaded ${symptoms.length} symptoms`
            );


        } catch (error) {

            console.error(
                "Failed to load symptoms:",
                error
            );


            detectedSymptomsContainer.innerHTML = `
                <p class="empty-message">
                    Unable to connect to prediction server.
                </p>
            `;

        }

    }

    // PREDICT
  
    // DISPLAY SHAP EXPLANATION

    function displaySHAPExplanation(explanation) {

        shapList.innerHTML = "";

        if (!Array.isArray(explanation) || explanation.length === 0) {
            shapSection.classList.add("hidden");
            return;
        }

        explanation.forEach(item => {

            const row = document.createElement("div");
            row.className = "shap-item";

            const symptom = document.createElement("span");
            symptom.className = "shap-symptom";
            symptom.textContent = formatSymptomName(item.symptom || "");

            const value = document.createElement("span");
            const shapValue = Number(item.shap_value || 0);

            value.className = "shap-value";

            if (item.influence === "positive") {
                value.classList.add("shap-positive");
            } else if (item.influence === "negative") {
                value.classList.add("shap-negative");
            } else {
                value.classList.add("shap-neutral");
            }

            const sign = shapValue > 0 ? "+" : "";
            value.textContent = `${sign}${shapValue.toFixed(4)}`;

            row.appendChild(symptom);
            row.appendChild(value);
            shapList.appendChild(row);
        });

        shapSection.classList.remove("hidden");
    }


    predictButton.addEventListener(
        "click",
        async () => {

            if (
                selectedSymptoms.size === 0
            ) {

                alert(
                    "Please describe your symptoms and click Analyze Symptoms first."
                );

                return;

            }


            predictButton.disabled =
                true;

            predictButton.textContent =
                "Predicting...";


            try {

                const model =
                    modelSelect.value;


                // Create complete vector

                const symptomData = {};


                symptoms.forEach(
                    symptom => {

                        symptomData[symptom] =
                            selectedSymptoms.has(
                                symptom
                            )
                                ? 1
                                : 0;

                    }
                );


                console.log(
                    "Prediction model:",
                    model
                );


                console.log(
                    "Selected symptoms:",
                    [...selectedSymptoms]
                );


                const response =
                    await fetch(
                        `${API_URL}/api/predict`,
                        {
                            method: "POST",

                            headers: {
                                "Content-Type":
                                    "application/json"
                            },

                            body: JSON.stringify({
                                model,
                                symptoms:
                                    symptomData
                            })
                        }
                    );


                const result =
                    await response.json();


                console.log(
                    "Prediction result:",
                    result
                );


                if (
                    !response.ok ||
                    !result.success
                ) {

                    throw new Error(
                        result.error ||
                        "Prediction failed"
                    );

                }


                // RESULT
                diseaseResult.textContent =
                    result.disease;


                const confidence =
                    Number(
                        result.confidence || 0
                    );


                confidenceValue.textContent =
                    `${confidence.toFixed(2)}%`;


                confidenceBar.style.width =
                    `${Math.min(
                        Math.max(
                            confidence,
                            0
                        ),
                        100
                    )}%`;


                modelResult.textContent =
                    `Model used: ${result.model}`;


                // Show SHAP explanation only for ANN and DNN
                if (model === "ann" || model === "dnn") {
                    displaySHAPExplanation(result.explanation);
                } else {
                    shapList.innerHTML = "";
                    shapSection.classList.add("hidden");
                }


                resultCard.classList.remove(
                    "hidden"
                );


                resultCard.scrollIntoView({
                    behavior: "smooth",
                    block: "center"
                });


            } catch (error) {

                console.error(
                    "Prediction error:",
                    error
                );


                alert(
                    `Prediction failed: ${error.message}`
                );


            } finally {

                predictButton.disabled =
                    false;

                predictButton.textContent =
                    "Predict Disease";

            }

        }
    );



    symptomInput.addEventListener(
        "keydown",
        event => {

            if (
                (event.ctrlKey ||
                    event.metaKey) &&
                event.key === "Enter"
            ) {

                analyzeButton.click();

            }

        }
    );


 

    loadSymptoms();

});