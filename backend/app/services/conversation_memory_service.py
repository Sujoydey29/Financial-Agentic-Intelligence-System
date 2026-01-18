"""Conversation Memory Service - Persistent multi-turn conversations with context management"""
import logging
from typing import List, Dict, Optional, Any
from datetime import datetime
from collections import deque

logger = logging.getLogger(__name__)


class Message:
    """Represents a message in conversation"""
    
    def __init__(self, message_id: str, role: str, content: str, 
                 metadata: Optional[Dict] = None):
        self.message_id = message_id
        self.role = role  # user, assistant, system
        self.content = content
        self.metadata = metadata or {}
        self.created_at = datetime.now()
        self.tokens_used = 0
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "message_id": self.message_id,
            "role": self.role,
            "content": self.content,
            "metadata": self.metadata,
            "created_at": self.created_at.isoformat(),
            "tokens_used": self.tokens_used
        }


class ConversationContext:
    """Manages context window for multi-turn conversations"""
    
    def __init__(self, max_context_tokens: int = 4096, max_messages: int = 20):
        """
        Initialize context manager
        
        Args:
            max_context_tokens: Maximum tokens in context window
            max_messages: Maximum messages to keep in context
        """
        self.max_context_tokens = max_context_tokens
        self.max_messages = max_messages
        self.messages: deque = deque(maxlen=max_messages)
        self.current_tokens = 0
    
    def add_message(self, message: Message) -> bool:
        """Add message to context"""
        try:
            # Estimate tokens (rough: 1 token ≈ 4 characters)
            estimated_tokens = len(message.content) // 4
            message.tokens_used = estimated_tokens
            
            # Check if adding this message would exceed context
            if (self.current_tokens + estimated_tokens) > self.max_context_tokens:
                # Remove oldest message
                if self.messages:
                    old_msg = self.messages[0]
                    self.current_tokens -= old_msg.tokens_used
            
            self.messages.append(message)
            self.current_tokens += estimated_tokens
            
            logger.debug(f"📨 Added message: {message.role} ({estimated_tokens} tokens)")
            return True
        
        except Exception as e:
            logger.error(f"Message addition error: {e}")
            return False
    
    def get_context_window(self) -> List[Dict]:
        """Get current context window as list of message dicts"""
        return [m.to_dict() for m in self.messages]
    
    def get_context_text(self) -> str:
        """Get context as formatted text"""
        try:
            lines = []
            for msg in self.messages:
                role = msg.role.upper()
                lines.append(f"{role}: {msg.content}")
            return "\n\n".join(lines)
        except Exception as e:
            logger.error(f"Context text generation error: {e}")
            return ""
    
    def get_statistics(self) -> Dict:
        """Get context statistics"""
        return {
            "message_count": len(self.messages),
            "current_tokens": self.current_tokens,
            "max_tokens": self.max_context_tokens,
            "utilization_percent": (self.current_tokens / self.max_context_tokens * 100) if self.max_context_tokens > 0 else 0,
            "available_tokens": max(0, self.max_context_tokens - self.current_tokens)
        }
    
    def clear(self):
        """Clear all messages"""
        self.messages.clear()
        self.current_tokens = 0
        logger.info("📭 Context cleared")


class Conversation:
    """Represents a complete conversation"""
    
    def __init__(self, conversation_id: str, user_id: str, title: str = ""):
        self.conversation_id = conversation_id
        self.user_id = user_id
        self.title = title or "New Conversation"
        self.messages: List[Message] = []
        self.context = ConversationContext()
        self.created_at = datetime.now()
        self.updated_at = datetime.now()
        self.is_active = True
    
    def add_message(self, role: str, content: str, metadata: Optional[Dict] = None) -> Optional[Message]:
        """Add message to conversation"""
        try:
            import uuid
            message = Message(str(uuid.uuid4()), role, content, metadata)
            
            self.messages.append(message)
            self.context.add_message(message)
            self.updated_at = datetime.now()
            
            logger.debug(f"📨 Added {role} message to conversation {self.conversation_id}")
            return message
        except Exception as e:
            logger.error(f"Message addition error: {e}")
            return None
    
    def get_conversation_history(self, limit: int = 0) -> List[Dict]:
        """Get conversation history"""
        messages = self.messages if limit == 0 else self.messages[-limit:]
        return [m.to_dict() for m in messages]
    
    def summarize_conversation(self) -> str:
        """Create a brief summary of conversation (first + last messages)"""
        try:
            if not self.messages:
                return "Empty conversation"
            
            first_msg = self.messages[0].content[:100]
            last_msg = self.messages[-1].content[:100]
            
            return f"Started with: '{first_msg}...' | Latest: '{last_msg}...'"
        except Exception as e:
            logger.error(f"Summarization error: {e}")
            return "Unable to summarize"
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "conversation_id": self.conversation_id,
            "user_id": self.user_id,
            "title": self.title,
            "message_count": len(self.messages),
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "is_active": self.is_active,
            "summary": self.summarize_conversation()
        }


class ConversationManager:
    """Manages multiple conversations"""
    
    def __init__(self):
        """Initialize manager"""
        self.conversations: Dict[str, Conversation] = {}
        self.user_conversations: Dict[str, List[str]] = {}
        logger.info("✅ ConversationManager initialized")
    
    def create_conversation(self, user_id: str, title: str = "") -> Optional[Conversation]:
        """Create a new conversation"""
        try:
            import uuid
            conversation_id = str(uuid.uuid4())
            
            conversation = Conversation(conversation_id, user_id, title)
            self.conversations[conversation_id] = conversation
            
            # Track user conversations
            if user_id not in self.user_conversations:
                self.user_conversations[user_id] = []
            self.user_conversations[user_id].append(conversation_id)
            
            logger.info(f"✅ Created conversation: {conversation_id}")
            return conversation
        except Exception as e:
            logger.error(f"Creation error: {e}")
            return None
    
    def get_conversation(self, conversation_id: str) -> Optional[Conversation]:
        """Get a conversation"""
        return self.conversations.get(conversation_id)
    
    def get_user_conversations(self, user_id: str, limit: int = 20) -> List[Dict]:
        """Get all conversations for a user"""
        try:
            conv_ids = self.user_conversations.get(user_id, [])
            conversations = [self.conversations[cid] for cid in conv_ids if cid in self.conversations]
            
            # Sort by updated_at descending
            conversations.sort(key=lambda c: c.updated_at, reverse=True)
            
            return [c.to_dict() for c in conversations[-limit:]]
        except Exception as e:
            logger.error(f"Retrieval error: {e}")
            return []
    
    def add_message_to_conversation(self, conversation_id: str, role: str,
                                   content: str, metadata: Optional[Dict] = None) -> Optional[Message]:
        """Add message to existing conversation"""
        try:
            conversation = self.get_conversation(conversation_id)
            if not conversation:
                return None
            
            return conversation.add_message(role, content, metadata)
        except Exception as e:
            logger.error(f"Message addition error: {e}")
            return None
    
    def close_conversation(self, conversation_id: str) -> bool:
        """Close a conversation"""
        try:
            if conversation_id not in self.conversations:
                return False
            
            self.conversations[conversation_id].is_active = False
            logger.info(f"✅ Closed conversation: {conversation_id}")
            return True
        except Exception as e:
            logger.error(f"Close error: {e}")
            return False
    
    def delete_conversation(self, conversation_id: str) -> bool:
        """Delete a conversation"""
        try:
            if conversation_id not in self.conversations:
                return False
            
            conv = self.conversations[conversation_id]
            
            # Remove from user conversations
            if conv.user_id in self.user_conversations:
                self.user_conversations[conv.user_id] = [
                    c for c in self.user_conversations[conv.user_id]
                    if c != conversation_id
                ]
            
            del self.conversations[conversation_id]
            logger.info(f"✅ Deleted conversation: {conversation_id}")
            return True
        except Exception as e:
            logger.error(f"Delete error: {e}")
            return False
    
    def get_context_for_conversation(self, conversation_id: str) -> Optional[Dict]:
        """Get context for conversation"""
        try:
            conversation = self.get_conversation(conversation_id)
            if not conversation:
                return None
            
            return {
                "context_window": conversation.context.get_context_window(),
                "context_text": conversation.context.get_context_text(),
                "statistics": conversation.context.get_statistics()
            }
        except Exception as e:
            logger.error(f"Context retrieval error: {e}")
            return None
    
    def get_statistics(self) -> Dict:
        """Get manager statistics"""
        try:
            active_convs = sum(1 for c in self.conversations.values() if c.is_active)
            total_messages = sum(len(c.messages) for c in self.conversations.values())
            
            return {
                "total_conversations": len(self.conversations),
                "active_conversations": active_convs,
                "total_messages": total_messages,
                "avg_messages_per_conversation": (total_messages / len(self.conversations)) if self.conversations else 0,
                "total_users": len(self.user_conversations)
            }
        except Exception as e:
            logger.error(f"Statistics error: {e}")
            return {}


# Global instance
_manager: Optional[ConversationManager] = None


def get_conversation_manager() -> ConversationManager:
    """Get or create conversation manager"""
    global _manager
    if _manager is None:
        _manager = ConversationManager()
    return _manager
