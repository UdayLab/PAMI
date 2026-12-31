{{ objname | escape | underline }}

.. currentmodule:: {{ module }}
{% if fullname in videos %}
.. raw:: html

   {{ videos[fullname] }}
{% endif %}
.. autoclass:: {{ objname }}
   :members:
   :inherited-members:

   {% block methods %}
   {% if methods %}
   .. rubric:: Methods

   .. autosummary::
      :nosignatures:
   {% for item in methods %}
   {%- if not item.startswith('_') and item not in ['startMine'] %}
      ~{{ name }}.{{ item }}
   {%- endif -%}
   {%- endfor %}
   {% endif %}
   {% endblock %}
