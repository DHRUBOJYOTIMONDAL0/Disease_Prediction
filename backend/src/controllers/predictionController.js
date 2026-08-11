import { listSymptoms, predict } from '../services/predictionService.js';
export const getSymptoms = (_req, res, next) => { try { res.json({ symptoms: listSymptoms() }); } catch (error) { next(error); } };
export const predictDisease = (req, res, next) => {
  try {
    const { symptoms } = req.body;
    if (!Array.isArray(symptoms) || symptoms.length === 0) return res.status(400).json({ error: 'Provide at least one symptom.' });
    res.json(predict(symptoms));
  } catch (error) { next(error); }
};
