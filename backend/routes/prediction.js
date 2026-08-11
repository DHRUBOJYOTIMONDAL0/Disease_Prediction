const express = require("express");
const { spawn } = require("child_process");
const path = require("path");

const router = express.Router();

router.post("/", (req, res) => {
    try {
        const { model, symptoms } = req.body;

        // Validate model
        const allowedModels = [
            "logistic_regression",
            "random_forest",
            "svm",
            "ann",
            "dnn"
        ];

        if (!model) {
            return res.status(400).json({
                success: false,
                error: "Model is required"
            });
        }

        if (!allowedModels.includes(model)) {
            return res.status(400).json({
                success: false,
                error: "Invalid model",
                allowedModels
            });
        }

        // Validate symptoms
        if (!symptoms || typeof symptoms !== "object") {
            return res.status(400).json({
                success: false,
                error: "Symptoms must be an object"
            });
        }

        // Project root
        const projectRoot = path.join(__dirname, "../..");

        // Python executable inside .venv
        const pythonPath = path.join(
            projectRoot,
            ".venv",
            "bin",
            "python"
        );

        // Python API script
        const pythonScript = path.join(
            projectRoot,
            "python",
            "prediction",
            "predict_api.py"
        );

        console.log("Model:", model);
        console.log("Python:", pythonPath);

        // Start Python process
        const pythonProcess = spawn(
            pythonPath,
            [pythonScript],
            {
                cwd: projectRoot
            }
        );

        let output = "";
        let errorOutput = "";

        // Python output
        pythonProcess.stdout.on("data", (data) => {
            output += data.toString();
        });

        // Python errors
        pythonProcess.stderr.on("data", (data) => {
            errorOutput += data.toString();
        });

        // Python finished
        pythonProcess.on("close", (code) => {

            if (code !== 0) {
                console.error("Python Error:");
                console.error(errorOutput);

                return res.status(500).json({
                    success: false,
                    error: "Prediction failed",
                    details: errorOutput
                });
            }

            try {
                const result = JSON.parse(output);

                return res.json({
                    success: true,
                    ...result
                });

            } catch (error) {

                console.error("Invalid Python response:");
                console.error(output);

                return res.status(500).json({
                    success: false,
                    error: "Invalid response from prediction engine"
                });
            }
        });

        // Send request to Python
        pythonProcess.stdin.write(
            JSON.stringify({
                model,
                symptoms
            })
        );

        pythonProcess.stdin.end();

    } catch (error) {

        console.error(error);

        return res.status(500).json({
            success: false,
            error: "Internal server error"
        });
    }
});

module.exports = router;