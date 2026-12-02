// Test-only PostgreSQL engine for environments where TCP/Unix sockets are unavailable.
import readline from 'node:readline';
const { PGlite } = await import(process.env.TABULAIRITY_PGLITE_MODULE);
const db = new PGlite();
await db.waitReady;
process.stdout.write('{"ready":true}\n');
for await (const line of readline.createInterface({ input: process.stdin })) {
  try {
    const { sql, params } = JSON.parse(line);
    const result = await db.query(sql, params);
    process.stdout.write(JSON.stringify({rows: result.rows.map(row => Object.values(row)), rowcount: result.affectedRows ?? result.rows.length})+'\n');
  } catch (error) {
    process.stdout.write(JSON.stringify({error: error.message})+'\n');
  }
}
await db.close();
