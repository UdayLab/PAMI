"""The pictures of the algorithm pages, drawn by ``pami_drawing.py`` from the docstrings.

The directive ``.. pami-picture:: PAMI.frequentPattern.basic.Apriori.Apriori`` shows the example of an algorithm. It is added
to every algorithm automatically, so that a new algorithm gets its picture from its docstring; an algorithm of
``ANIMATIONS`` also gets the animation of its steps.
"""
from docutils import nodes
from docutils.parsers.rst import Directive, directives
from sphinx.transforms.post_transforms import SphinxPostTransform

from pami_drawing import FAMILY, ROOT, picture

#: algorithm -> (animation in finalSphinxDocs/images, its description)
ANIMATIONS = {
    'PAMI.frequentPattern.basic.Apriori.Apriori':
        ('apriori.gif', 'Apriori counts candidates level by level and drops the infrequent ones'),
    'PAMI.frequentPattern.basic.ECLAT.ECLAT':
        ('eclat.gif', 'ECLAT intersects the sets of transaction identifiers of two patterns'),
    'PAMI.frequentPattern.basic.FPGrowth.FPGrowth':
        ('fpgrowth.gif', 'FP-growth inserts the transactions into a prefix tree and reads the patterns from it'),
    'PAMI.periodicFrequentPattern.basic.PFPGrowth.PFPGrowth':
        ('periodicity.gif', 'The periodicity of a pattern is its longest absence')}


class PictureDirective(Directive):
    """``.. pami-picture:: <full name of an algorithm>``, with the options ``animation`` and ``output``, the columns of the result."""

    required_arguments = 1
    option_spec = {'animation': directives.flag, 'output': directives.unchanged}

    def run(self):
        name = self.arguments[0]
        self.state.document.settings.env.note_dependency(str(ROOT / (name.rpartition('.')[0].replace('.', '/') + '.py')))
        drawn = picture(name, self.options.get('output', ''))
        result = [nodes.raw('', drawn, format='html')] if drawn else []
        if 'animation' in self.options and name in ANIMATIONS:
            file, text = ANIMATIONS[name]
            figure = nodes.figure('', nodes.image(uri=f'/images/{file}', alt=text, width='100%'), nodes.caption('', text + '.'))
            result.append(figure)
        return result


class StillAnimations(SphinxPostTransform):
    """A PDF cannot show an animation, so that the description takes its place."""

    default_priority = 5
    builders = ('latex',)

    def run(self, **options):
        for image in list(self.document.findall(nodes.image)):
            if image['uri'].endswith('.gif'):
                text = nodes.emphasis('', f'[{image.get("alt", "Animation")}; see the online documentation]')
                image.replace_self(text if isinstance(image.parent, nodes.TextElement) else nodes.paragraph('', '', text))


def _insert(app, what, name, obj, options, lines):
    """Add the picture after the first paragraph of the docstring of an algorithm."""
    if what != 'class' or not FAMILY.match(name) or 'extras' in name:
        return
    if '>>> ' not in '\n'.join(lines):
        return
    end = next((number for number, line in enumerate(lines) if number and not line.strip()), len(lines))
    columns = getattr(obj, '_frameColumns', None)
    if getattr(getattr(obj, 'getPatternsAsDataFrame', None), '__module__', None) != 'PAMI._minerBase':
        columns = None                                    # the class builds another data frame
    output = [f'   :output: {", ".join(f"``{column}``" for column in columns)}'] if columns else []
    lines[end:end] = ['', f'.. pami-picture:: {name}', '   :animation:', *output, '']


def setup(app):
    app.add_directive('pami-picture', PictureDirective)
    app.connect('autodoc-process-docstring', _insert, priority=400)    # before Napoleon
    app.add_post_transform(StillAnimations)
    app.add_js_file('pami-pictures.js', loading_method='defer')
    return {'parallel_read_safe': True, 'parallel_write_safe': True}
