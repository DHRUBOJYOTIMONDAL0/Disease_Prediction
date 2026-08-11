import { Router } from 'express';
import { getSymptoms, predictDisease } from '../controllers/predictionController.js';
const router = Router();
router.get('/symptoms', getSymptoms);
router.post('/predict', predictDisease);
export default router;
