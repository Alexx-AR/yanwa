export default function Home() {
  return (
    <main className="home">
      <h1>Yanwa</h1>
      <p>A voice assistant with eyes.</p>
      <nav className="home-links">
        <a href="/phone" className="home-link">
          <b>Phone</b>
          <span>Open this on the iPhone to stream the camera</span>
        </a>
        <a href="/dashboard" className="home-link">
          <b>Dashboard</b>
          <span>Open this on the laptop to watch live</span>
        </a>
      </nav>
    </main>
  );
}
