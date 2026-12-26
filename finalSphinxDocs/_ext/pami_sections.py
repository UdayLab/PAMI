"""The right panel of the algorithm pages: the sections of the docstring, a notebook, the citation and links.

Napoleon renders the sections of a NumPy docstring (Parameters, Notes, References, ...) as rubrics and field lists,
which Sphinx does not put into the table of contents of a page. On every page generated for an algorithm
(``api/generated/*``), this extension gives each section of the class docstring an anchor and lists the sections, in
the order of the docstring, in the right panel (template ``pami-sections.html``). It also passes to the templates
the notebook of the algorithm, if the repository has one (``pami-tryit.html``), and the first reference of the
docstring, the publication of the algorithm (``pami-cite.html``).
"""
import os
import re

from docutils import nodes
from sphinx import addnodes

# section titles as Napoleon renders them -> title in the panel
_TITLES = {'Parameters': 'Parameters', 'Variables': 'Attributes', 'Attributes': 'Attributes', 'Validity constraints': 'Validity constraints', 'Notes': 'Notes',
           'How it works': 'How it works', 'References': 'References', 'Examples': 'Examples',
           'Methods': 'Methods', 'See also': 'See also', 'See Also': 'See also'}


def _slug(title):
    return 'pami-' + re.sub(r'[^a-z0-9]+', '-', title.lower()).strip('-')


def _classNode(doctree):
    for desc in doctree.findall(addnodes.desc):
        if desc.get('objtype') == 'class':
            return desc
    return None


def _collect(app, doctree, docname):
    if 'generated/' not in docname:
        return
    desc = _classNode(doctree)
    if desc is None:
        return
    signature = next(iter(desc.findall(addnodes.desc_signature)), None)
    content = next(iter(desc.findall(addnodes.desc_content)), None)
    if content is None:
        return
    sections = []
    if signature is not None and signature['ids']:
        sections.append(('Overview', signature['ids'][0]))
    reference = None
    for child in content.children:
        title = None
        if isinstance(child, nodes.rubric):
            title = _TITLES.get(child.astext().strip())
            target = child
        elif isinstance(child, nodes.field_list):
            for field in child.children:
                name = field[0]
                text = name.astext().strip()
                if text == 'Variables':                  # napoleon_use_ivar renders Attributes as Variables
                    name.children = [nodes.Text('Attributes')]
                    text = 'Attributes'
                if text in ('Parameters', 'Attributes'):
                    _anchor(name, text, sections)        # the <dt> of the field carries the anchor
            continue
        elif isinstance(child, addnodes.seealso):
            title, target = 'See also', child
        elif isinstance(child, (nodes.citation, nodes.footnote)) and reference is None:
            reference = child
            continue
        if title:
            _anchor(target, title, sections)
    doctree['pami_sections'] = sections
    if reference is not None:
        text = reference.astext()
        text = re.sub(r'^\s*\d+\s*', '', text).strip()      # drop the label [1]
        text = re.sub(r'\s*https?://\S+\s*$', '', text)       # the link is shown separately
        links = [n['refuri'] for n in reference.findall(nodes.reference) if 'refuri' in n]
        doctree['pami_reference'] = (text, links[0] if links else None)
    doctree['pami_notebook'] = _notebook(docname, app.config.pami_repository)


def _anchor(node, title, sections):
    anchor = _slug(title)
    if anchor not in node['ids']:
        node['ids'].append(anchor)
    if all(a != anchor for _, a in sections):
        sections.append((title, anchor))


def _notebook(docname, repository):
    """``notebooks/<family>/<kind>/<Class>.ipynb`` for the page ``PAMI.<family>.<kind>.<Module>.<Class>``."""
    parts = os.path.basename(docname).split('.')
    if len(parts) < 4 or parts[0] != 'PAMI':
        return None
    family, kind, cls = parts[1], parts[2], parts[-1]
    path = os.path.join('notebooks', family, kind, cls + '.ipynb')
    return path if os.path.isfile(os.path.join(repository, path)) else None


def _context(app, pagename, templatename, context, doctree):
    if doctree is None:
        return
    context['pami_sections'] = doctree.get('pami_sections')
    context['pami_reference'] = doctree.get('pami_reference')
    context['pami_notebook'] = doctree.get('pami_notebook')


def _defaults(app, config):
    if not config.pami_repository:                       # the documentation lives one level below the repository
        config.pami_repository = os.path.dirname(os.path.abspath(app.confdir))


def setup(app):
    app.add_config_value('pami_repository', '', 'env')
    app.connect('config-inited', _defaults)
    app.connect('doctree-resolved', _collect)
    app.connect('html-page-context', _context)
    return {'parallel_read_safe': True, 'parallel_write_safe': True}
