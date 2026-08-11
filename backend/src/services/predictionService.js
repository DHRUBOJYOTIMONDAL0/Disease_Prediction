import { spawnSync } from 'child_process';
import path from 'path';
import { fileURLToPath } from 'url';
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const script = path.join(root, 'python/prediction/predict.py');

export function listSymptoms() {
  // Kept as a helpful fallback; dynamically derived labels are used by the trained model.
  return ['fever', 'cough', 'headache', 'fatigue', 'nausea', 'sore_throat', 'runny_nose', 'body_pain'];
}
export function predict(symptoms) {
  const result = spawnSync(process.env.PYTHON_BIN || 'python3', [script, ...symptoms], { encoding: 'utf8' });
  if (result.error || result.status !== 0) throw new Error(result.stderr || 'Prediction model is unavailable. Train models first.');
  let prediction;
  try { prediction = JSON.parse(result.stdout); } catch { throw new Error('Could not read model response.'); }
  return { ...prediction, disclaimer: 'This is an educational prediction, not medical advice.' };
}
