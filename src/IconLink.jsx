import LinkIcon from "./LinkIcon.jsx";

function IconLink({ icon, href, children }) {
  return (
    <a className="icon-link" href={href} target="_blank" rel="noopener noreferrer">
      <LinkIcon name={icon} />
      {children}
    </a>
  );
}

export default IconLink;
