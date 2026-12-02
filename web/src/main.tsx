import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./styles.css";
import Phone from "./pages/Phone";
import Dashboard from "./pages/Dashboard";
import Home from "./pages/Home";

const path = location.pathname.replace(/\/+$/, "");
const Page = path === "/phone" ? Phone : path === "/dashboard" ? Dashboard : Home;
document.body.dataset.page = path.slice(1) || "home";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <Page />
  </StrictMode>,
);
