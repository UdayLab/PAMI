.. _api-chat:

PAMI.assistant, PAMI.chat and PAMI.gui
======================================

This page documents the programming interface of the assistant that answers questions on PAMI, and of the chats in the
terminal and in the browser, which the user guide describes in :doc:`../user_guide/chat`.

PAMI.assistant
--------------

.. autoclass:: PAMI.assistant.Assistant
   :members:

.. autoclass:: PAMI.assistant.Answer

.. autofunction:: PAMI.assistant.detect

.. autofunction:: PAMI.assistant.findModels

.. autoclass:: PAMI.assistant.Discovery

.. autoclass:: PAMI.assistant.FoundModel

.. py:data:: PAMI.assistant.DEFAULT_MODEL
   :type: str

   The name of the model that ``Assistant()`` loads if no other is chosen.

.. py:data:: PAMI.assistant.MODELS
   :type: Mapping

   The open-weight models that the assistant can download, by their names.

PAMI.chat
---------

A package can add its own language models with a subclass of :class:`~PAMI.chat.ChatProvider`.

.. autoclass:: PAMI.chat.ChatProvider
   :members:

.. autoclass:: PAMI.chat.Setting

.. autofunction:: PAMI.chat.registerProvider

.. autoexception:: PAMI.chat.ChatError

PAMI.gui
--------

.. autofunction:: PAMI.gui.launch
