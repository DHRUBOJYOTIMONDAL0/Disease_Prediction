import express from 'express';
import cors from 'cors';
import predictionRoutes from '../routes/predictionRoutes.js';
import errorHandler from '../middleware/errorHandler.js';

const app = express();
app.use(cors());
app.use(express.json());
app.get('/api/health', (_req, res) => res.json({ status: 'ok' }));
app.use('/api', predictionRoutes);
app.use(errorHandler);
export default app;
