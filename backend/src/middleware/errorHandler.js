export default function errorHandler(error, _req, res, _next) {
  console.error(error.message);
  res.status(500).json({ error: error.message || 'Internal server error' });
}
