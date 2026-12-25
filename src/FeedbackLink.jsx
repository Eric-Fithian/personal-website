import "@fontsource/caveat/latin-600.css";
import IconLink from "./IconLink.jsx";

const FORM_URL = "https://docs.google.com/forms/d/e/1FAIpQLSewZiOiGz-sKBCb_Vn-srn28KNbb0f6tddI1GtHQCSXeqFMyw/viewform";

function FeedbackLink() {
  return (
    <span className="feedback-link">
      <IconLink icon="feedback" href={FORM_URL}>Anonymous feedback</IconLink>
      <span className="gradient-note">
        <svg viewBox="0 0 40 24" aria-hidden="true">
          <path d="M38 17C32 8 27 8 22 12S11 16 3 11" />
          <path d="M11 5.5Q7 9 3 11Q7 13.5 9.5 18" />
        </svg>
        <span>Please provide<br />gradients! :)</span>
      </span>
    </span>
  );
}

export default FeedbackLink;
