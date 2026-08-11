const express = require("express");
const cors = require("cors");
const fs = require("fs");
const path = require("path");

const predictionRoutes = require("./routes/prediction");

const app = express();

// Middleware
app.use(cors());
app.use(express.json());


app.use("/api/predict", predictionRoutes);



app.get("/api/symptoms", (req, res) => {
    try {

        const datasetPath = path.join(
            __dirname,
            "../dataset/processed/final_training.csv"
        );

        const firstLine = fs
            .readFileSync(datasetPath, "utf8")
            .split(/\r?\n/)[0];

        const symptoms = firstLine
            .split(",")
            .map(column => column.trim())
            .filter(column => {
                return (
                    column &&
                    column.toLowerCase() !== "prognosis"
                );
            });

        res.json({
            success: true,
            count: symptoms.length,
            symptoms: symptoms
        });

    } catch (error) {

        console.error(
            "Failed to load symptoms:",
            error
        );

        res.status(500).json({
            success: false,
            error: "Unable to load symptoms"
        });
    }
});



app.get("/", (req, res) => {

    res.json({
        success: true,
        message: "Disease Prediction API is running"
    });

});



const PORT = 5001;

app.listen(PORT, () => {

    console.log(
        `Disease Prediction API running on http://localhost:${PORT}`
    );

});